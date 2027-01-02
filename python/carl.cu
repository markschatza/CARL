#include <algorithm>
#include <cstdint>
#include <cstring>
#include <deque>
#include <initializer_list>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "RLEnvironment.cuh"
#include "EnvIO.cuh"
#include "Physics/BoostPads.cuh"
#include "State/Replay.cuh"

namespace py = pybind11;

static GameMode parseGameMode(py::object modeObj)
{
    if (py::isinstance<py::str>(modeObj))
    {
        std::string s = modeObj.cast<std::string>();
        std::transform(s.begin(), s.end(), s.begin(),
            [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (s == "soccar") return GAME_MODE_SOCCAR;
        if (s == "hoops")  return GAME_MODE_HOOPS;
        throw py::value_error("game_mode must be 'soccar' or 'hoops'");
    }
    if (py::isinstance<py::int_>(modeObj) && !py::isinstance<py::bool_>(modeObj))
    {
        const int v = modeObj.cast<int>();
        if (v == GAME_MODE_SOCCAR) return GAME_MODE_SOCCAR;
        if (v == GAME_MODE_HOOPS)  return GAME_MODE_HOOPS;
        throw py::value_error("game_mode integer must be GAME_MODE_SOCCAR (0) or GAME_MODE_HOOPS (1)");
    }
    throw py::type_error("game_mode must be a string ('soccar' or 'hoops') or GameMode int");
}

static const char* gameModeName(GameMode mode)
{
    return mode == GAME_MODE_HOOPS ? "hoops" : "soccar";
}

static HitboxType parseHitbox(py::object obj, const char* argName)
{
    if (py::isinstance<py::str>(obj))
    {
        std::string s = obj.cast<std::string>();
        std::transform(s.begin(), s.end(), s.begin(),
            [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (s == "octane")  return HITBOX_OCTANE;
        if (s == "dominus") return HITBOX_DOMINUS;
        throw py::value_error(std::string(argName) + " must be 'octane' or 'dominus'");
    }
    if (py::isinstance<py::int_>(obj) && !py::isinstance<py::bool_>(obj))
    {
        const int v = obj.cast<int>();
        if (v == HITBOX_OCTANE)  return HITBOX_OCTANE;
        if (v == HITBOX_DOMINUS) return HITBOX_DOMINUS;
        throw py::value_error(std::string(argName) + " integer must be HITBOX_OCTANE (0) or HITBOX_DOMINUS (1)");
    }
    throw py::type_error(std::string(argName) + " must be a string ('octane' or 'dominus') or HitboxType int");
}

static std::optional<BallPredHorizons> parseBallPredTicks(py::object obj)
{
    if (obj.is_none()) return std::nullopt;
    if (!py::isinstance<py::sequence>(obj) || py::isinstance<py::str>(obj))
    {
        throw py::type_error("ball_prediction_ticks must be a sequence of 5 positive integers");
    }
    py::sequence seq = obj.cast<py::sequence>();
    if (py::len(seq) != BALL_PRED_COUNT)
    {
        throw py::value_error("ball_prediction_ticks must have length 5");
    }
    BallPredHorizons h{};
    int prev = 0;
    for (int i = 0; i < BALL_PRED_COUNT; i++)
    {
        py::object item = seq[i];
        if (!py::isinstance<py::int_>(item) || py::isinstance<py::bool_>(item))
        {
            throw py::type_error("ball_prediction_ticks entries must be integers");
        }
        const int v = item.cast<int>();
        if (v <= prev)
        {
            throw py::value_error("ball_prediction_ticks must be strictly increasing positive integers");
        }
        h.ticks[i] = v;
        prev = v;
    }
    return h;
}

// Accept a DLPack capsule or order a producer onto CARL's CUDA stream.
static py::capsule toCapsule(py::object obj, cudaStream_t stream)
{
    if (py::isinstance<py::capsule>(obj))
    {
        return obj.cast<py::capsule>();
    }

    if (stream)
    {
        return obj.attr("__dlpack__")(
            py::arg("stream") = reinterpret_cast<intptr_t>(stream)
        ).cast<py::capsule>();
    }

    return obj.attr("__dlpack__")().cast<py::capsule>();
}

// Only delete if still named "dltensor" - consumers rename to prevent double-free
static void capsuleDeleter(PyObject* o)
{
    const char* name = PyCapsule_GetName(o);
    if (name && std::strcmp(name, "dltensor") == 0)
    {
        auto* t = static_cast<DLManagedTensor*>(
            PyCapsule_GetPointer(o, "dltensor"));

        if (t)
        {
            if (t->deleter) t->deleter(t);
            else delete t;
        }
    }
}

// Wrap DLManagedTensor in a capsule, deleter frees wrapper not EnvIO's buffer
static py::object tensorToCapsule(DLManagedTensor* tensor)
{
    tensor->deleter = [](DLManagedTensor* self) { delete self; };
    return py::capsule(tensor, "dltensor", capsuleDeleter);
}

template<typename T>
static py::object eventTensor(
    const DeviceArray<T>& array,
    int64_t* shape,
    int ndim)
{
    if (!array.ptr)
    {
        throw py::value_error("requested event capture is disabled");
    }

    if constexpr (std::is_same_v<T, float>)
    {
        return tensorToCapsule(makeFloatTensor(array.ptr, shape, ndim));
    }
    else
    {
        return tensorToCapsule(makeIntTensor(array.ptr, shape, ndim));
    }
}

struct TensorView
{
    py::capsule capsule;
    DLTensor tensor;
};

// DLPack owners are released on the Python thread after native reads complete.
struct PendingReset
{
    std::vector<py::object> inputs;
    cudaEvent_t complete = nullptr;
};

// Holds env + I/O, DLPack tensors to Python are non-owning views over EnvIO buffers
class EnvWrapper
{
    RLEnvironment env;
    EnvIO io;
    int frameskip;
    bool ballPrediction;
    bool transitionBallPrediction;
    bool ballPredFresh = false;
    int pendingBallPredAdvance = 0;
    bool packState;
    bool transitionObsDoneOnly;
    std::deque<PendingReset> pendingResets;
    std::vector<cudaEvent_t> eventPool;
    int64_t hitboxShape[2] = { 0, 0 };
    cudaGraphExec_t stepGraphExec = nullptr;
    cudaGraphExec_t continuousStepGraphExec = nullptr;
    cudaGraphExec_t substepGraphExec = nullptr;
    std::vector<int> substepGraphSpans;

    cudaEvent_t acquireEvent()
    {
        if (!eventPool.empty())
        {
            cudaEvent_t event = eventPool.back();
            eventPool.pop_back();
            return event;
        }

        cudaEvent_t event = nullptr;
        CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
        return event;
    }

    void destroyStepGraphs()
    {
        if (stepGraphExec || continuousStepGraphExec || substepGraphExec)
        {
            CUDA_CHECK(cudaStreamSynchronize(env.getStream()));
        }
        if (stepGraphExec)
        {
            CUDA_CHECK(cudaGraphExecDestroy(stepGraphExec));
            stepGraphExec = nullptr;
        }
        if (continuousStepGraphExec)
        {
            CUDA_CHECK(cudaGraphExecDestroy(continuousStepGraphExec));
            continuousStepGraphExec = nullptr;
        }
        if (substepGraphExec)
        {
            CUDA_CHECK(cudaGraphExecDestroy(substepGraphExec));
            substepGraphExec = nullptr;
            substepGraphSpans.clear();
        }
    }

    void finishStepBody()
    {
        io.packRewardsDones(env.getDeviceState(), frameskip);
        if (packState) io.packTransitionState(env.getDeviceState(), frameskip);
        io.packTransitionObs(
            env.getDeviceState(),
            transitionObsDoneOnly ? io.getDones() : nullptr);
        if (ballPrediction && transitionBallPrediction)
        {
            io.packTransitionBallPred(env.getDeviceState(), env.getDeviceArena(), frameskip);
        }
        env.resetDones(
            io.getMaxTicks(), io.getOvertimeTimeoutTicks(),
            io.getNoTouchTimeoutTicks(), io.events.buffer());
        if (ballPrediction)
        {
            if (transitionBallPrediction)
            {
                io.packBallPredForDones(env.getDeviceState(), env.getDeviceArena(), frameskip);
            }
            else
            {
                io.invalidateBallPredCache(io.getDones());
                ballPredFresh = false;
            }
        }
        io.packRawMatchState(env.getDeviceState());
        io.packObs(env.getDeviceState());
        if (packState) io.packState(env.getDeviceState());
    }

    void runStepBody(bool continuous)
    {
        io.events.clearBuffers();

        for (int tick = 0; tick < frameskip; tick++)
        {
            if (continuous)
            {
                env.step(io.getContinuousActions(), io.events.tickBuffer(tick));
            }
            else
            {
                env.step(io.getActions(), io.events.tickBuffer(tick));
            }
        }

        finishStepBody();
    }

    void runSubstepBody(const std::vector<int>& spans)
    {
        io.events.clearBuffers();

        int tick = 0;
        for (size_t seg = 0; seg < spans.size(); seg++)
        {
            const ContinuousControls* segPtr = io.getContinuousSubstepActions(static_cast<int>(seg));
            for (int k = 0; k < spans[seg]; k++)
            {
                env.step(segPtr, io.events.tickBuffer(tick++));
            }
        }

        finishStepBody();
    }

    void launchStepBody(bool continuous)
    {
        io.events.waitForConsumers();
        if (ballPrediction) io.ensureBallPredReady(frameskip);

        cudaGraphExec_t& graphExec = continuous
            ? continuousStepGraphExec
            : stepGraphExec;

        if (!graphExec)
        {
            cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(env.getStream(), &status) == cudaSuccess
                && status == cudaStreamCaptureStatusNone)
            {
                const cudaError_t err = cudaStreamBeginCapture(
                    env.getStream(), cudaStreamCaptureModeRelaxed);
                if (err == cudaSuccess)
                {
                    runStepBody(continuous);
                    cudaGraph_t graph = nullptr;
                    CUDA_CHECK(cudaStreamEndCapture(env.getStream(), &graph));
                    CUDA_CHECK(cudaGraphInstantiateWithFlags(&graphExec, graph, 0));
                    CUDA_CHECK(cudaGraphDestroy(graph));
                }
            }
        }

        if (graphExec)
        {
            CUDA_CHECK(cudaGraphLaunch(graphExec, env.getStream()));
            ballPredFresh = ballPrediction && transitionBallPrediction;
            if (ballPrediction && !transitionBallPrediction)
            {
                pendingBallPredAdvance += frameskip;
            }
            return;
        }

        runStepBody(continuous);
        ballPredFresh = ballPrediction && transitionBallPrediction;
        if (ballPrediction && !transitionBallPrediction)
        {
            pendingBallPredAdvance += frameskip;
        }
    }

    void launchSubstepBody(const std::vector<int>& spans)
    {
        io.events.waitForConsumers();
        if (ballPrediction) io.ensureBallPredReady(frameskip);

        if (substepGraphExec && substepGraphSpans != spans)
        {
            CUDA_CHECK(cudaStreamSynchronize(env.getStream()));
            CUDA_CHECK(cudaGraphExecDestroy(substepGraphExec));
            substepGraphExec = nullptr;
            substepGraphSpans.clear();
        }

        if (!substepGraphExec)
        {
            cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(env.getStream(), &status) == cudaSuccess
                && status == cudaStreamCaptureStatusNone)
            {
                const cudaError_t err = cudaStreamBeginCapture(
                    env.getStream(), cudaStreamCaptureModeRelaxed);
                if (err == cudaSuccess)
                {
                    runSubstepBody(spans);
                    cudaGraph_t graph = nullptr;
                    CUDA_CHECK(cudaStreamEndCapture(env.getStream(), &graph));
                    CUDA_CHECK(cudaGraphInstantiateWithFlags(&substepGraphExec, graph, 0));
                    CUDA_CHECK(cudaGraphDestroy(graph));
                    substepGraphSpans = spans;
                }
            }
        }

        if (substepGraphExec)
        {
            CUDA_CHECK(cudaGraphLaunch(substepGraphExec, env.getStream()));
        }
        else
        {
            runSubstepBody(spans);
        }

        ballPredFresh = ballPrediction && transitionBallPrediction;
        if (ballPrediction && !transitionBallPrediction)
        {
            pendingBallPredAdvance += frameskip;
        }
    }

    void releaseResetInputs()
    {
        while (!pendingResets.empty())
        {
            const cudaError_t status = cudaEventQuery(pendingResets.front().complete);
            if (status == cudaErrorNotReady) return;

            CUDA_CHECK(status);
            eventPool.push_back(pendingResets.front().complete);
            pendingResets.pop_front();
        }
    }

    void retainInputs(std::vector<py::capsule> capsules)
    {
        releaseResetInputs();
        std::vector<py::object> inputs(capsules.begin(), capsules.end());
        cudaEvent_t complete = acquireEvent();
        pendingResets.push_back({ std::move(inputs), complete });
        CUDA_CHECK(cudaEventRecord(complete, env.getStream()));
    }

    const int32_t* actionData(const DLManagedTensor* tensor) const
    {
        if (!tensor) throw py::value_error("invalid DLPack tensor");

        const DLTensor& t = tensor->dl_tensor;
        const bool validType = t.dtype.code == kDLInt
            && t.dtype.bits == 32 && t.dtype.lanes == 1;

        if (!validType)
        {
            throw py::type_error("actions must have dtype int32");
        }

        if (t.device.device_type != CARL_DL_DEVICE || t.device.device_id != 0)
        {
            throw py::value_error("actions must be on cuda:0");
        }

        bool dimMismatch = t.ndim != 3
                        || t.shape[0] != env.getNSim()
                        || t.shape[1] != env.getNCars()
                        || t.shape[2] != ACT_PER_CAR;

        if (dimMismatch)
        {
            throw py::value_error("actions must have shape [n_sim, n_cars, 7]");
        }

        bool strideMismatch = t.strides && (
               t.strides[2] != 1
            || t.strides[1] != ACT_PER_CAR
            || t.strides[0] != env.getNCars() * ACT_PER_CAR
        );

        if (strideMismatch)
        {
            throw py::value_error("actions must be contiguous");
        }

        return reinterpret_cast<const int32_t*>(
            static_cast<const char*>(t.data) + t.byte_offset);
    }

    const float* continuousActionData(const DLManagedTensor* tensor) const
    {
        if (!tensor) throw py::value_error("invalid DLPack tensor");

        const DLTensor& t = tensor->dl_tensor;
        const bool validType = t.dtype.code == kDLFloat
            && t.dtype.bits == 32 && t.dtype.lanes == 1;
        if (!validType)
        {
            throw py::type_error("continuous actions must have dtype float32");
        }
        if (t.device.device_type != CARL_DL_DEVICE || t.device.device_id != 0)
        {
            throw py::value_error("continuous actions must be on cuda:0");
        }
        const bool dimMismatch = t.ndim != 3
            || t.shape[0] != env.getNSim()
            || t.shape[1] != env.getNCars()
            || t.shape[2] != ACT_PER_CAR;
        if (dimMismatch)
        {
            throw py::value_error(
                "continuous actions must have shape [n_sim, n_cars, 7]");
        }
        const bool strideMismatch = t.strides && (
               t.strides[2] != 1
            || t.strides[1] != ACT_PER_CAR
            || t.strides[0] != env.getNCars() * ACT_PER_CAR
        );
        if (strideMismatch)
        {
            throw py::value_error("continuous actions must be contiguous");
        }

        return reinterpret_cast<const float*>(
            static_cast<const char*>(t.data) + t.byte_offset);
    }

    void validateTensor(
        const DLTensor& tensor,
        const char* name,
        std::initializer_list<int64_t> shape,
        uint8_t type,
        uint8_t bits) const
    {
        if (tensor.dtype.code != type
            || tensor.dtype.bits != bits
            || tensor.dtype.lanes != 1)
        {
            throw py::type_error(std::string(name) + " has an invalid dtype");
        }

        if (tensor.device.device_type != CARL_DL_DEVICE || tensor.device.device_id != 0)
        {
            throw py::value_error(std::string(name) + " must be on cuda:0");
        }

        if (tensor.ndim != static_cast<int32_t>(shape.size()))
        {
            throw py::value_error(std::string(name) + " has an invalid shape");
        }

        int dim = 0;
        int64_t stride = 1;
        for (int64_t expected : shape)
        {
            if (tensor.shape[dim++] != expected)
            {
                throw py::value_error(std::string(name) + " has an invalid shape");
            }
        }
        if (tensor.strides)
        {
            for (int i = tensor.ndim - 1; i >= 0; i--)
            {
                // Size-one dimensions may carry any stride while remaining
                // contiguous because they address only one element.
                if (tensor.shape[i] > 1 && tensor.strides[i] != stride)
                {
                    throw py::value_error(std::string(name) + " must be contiguous");
                }
                stride *= tensor.shape[i];
            }
        }
    }

    TensorView tensorData(
        py::object obj,
        const char* name,
        std::initializer_list<int64_t> shape,
        uint8_t type,
        uint8_t bits,
        bool orderStream = true) const
    {
        py::capsule capsule = toCapsule(obj, orderStream ? env.getStream() : nullptr);
        const DLManagedTensor* managed = capsule.get_pointer<DLManagedTensor>();
        if (!managed) throw py::value_error("invalid DLPack tensor");

        const DLTensor tensor = managed->dl_tensor;
        validateTensor(tensor, name, shape, type, bits);
        return { std::move(capsule), tensor };
    }

    TensorView selectionData(py::object obj, int& nSelected) const
    {
        py::capsule capsule = toCapsule(obj, env.getStream());
        const DLManagedTensor* managed = capsule.get_pointer<DLManagedTensor>();
        if (!managed) throw py::value_error("invalid DLPack tensor");

        const DLTensor tensor = managed->dl_tensor;
        const bool validType = tensor.dtype.code == kDLInt
            && tensor.dtype.bits == 64 && tensor.dtype.lanes == 1;
        if (!validType)
        {
            throw py::type_error("simulation_indices must have dtype int64");
        }
        if (tensor.device.device_type != CARL_DL_DEVICE || tensor.device.device_id != 0)
        {
            throw py::value_error("simulation_indices must be on cuda:0");
        }
        if (tensor.ndim != 1)
        {
            throw py::value_error("simulation_indices must be one-dimensional");
        }
        if (tensor.strides && tensor.strides[0] != 1)
        {
            throw py::value_error("simulation_indices must be contiguous");
        }
        if (tensor.shape[0] > env.getNSim())
        {
            throw py::value_error("too many simulation_indices");
        }

        nSelected = static_cast<int>(tensor.shape[0]);
        return { std::move(capsule), tensor };
    }

    static const void* data(const DLTensor& tensor)
    {
        return static_cast<const char*>(tensor.data) + tensor.byte_offset;
    }

public:
    EnvWrapper(
        int nSim,
        int nBlue,
        int nOrange,
        int seed,
        int frameskip,
        bool invertOrange,
        bool normalize,
        bool previousControls,
        bool captureBallTouches,
        bool captureEvents,
        bool boostPadTimers,
        bool ballPrediction,
        py::object gameModeObj,
        py::object ballPredictionTicks,
        bool packState,
        bool transitionObsDoneOnly,
        bool transitionBallPrediction,
        py::object blueHitboxObj,
        py::object orangeHitboxObj)
        : env(nSim, nBlue, nOrange, seed, parseGameMode(gameModeObj),
              parseHitbox(blueHitboxObj, "blue_hitbox"),
              parseHitbox(orangeHitboxObj, "orange_hitbox"))
        , io(nSim, env.getNCars(), env.getStream(), invertOrange, normalize,
             previousControls, frameskip, captureBallTouches, captureEvents,
             boostPadTimers, env.getGameMode())
        , frameskip(frameskip)
        , ballPrediction(ballPrediction)
        , transitionBallPrediction(transitionBallPrediction)
        , packState(packState)
        , transitionObsDoneOnly(transitionObsDoneOnly)
    {
        if (frameskip < 1)
        {
            throw py::value_error("frameskip must be at least 1");
        }
        hitboxShape[0] = env.getNSim();
        hitboxShape[1] = env.getNCars();

        if (auto parsed = parseBallPredTicks(ballPredictionTicks))
        {
            io.setBallPredHorizons(*parsed);
        }

        env.reset();
        io.packObs(env.getDeviceState());
        if (packState)
        {
            io.packState(env.getDeviceState());
            io.packTransitionState(env.getDeviceState(), 1);
        }
        io.packRewardsDones(env.getDeviceState(), 1);
        io.packRawMatchState(env.getDeviceState());
    }

    ~EnvWrapper()
    {
        destroyStepGraphs();

        if (!pendingResets.empty())
        {
            CUDA_CHECK(cudaStreamSynchronize(env.getStream()));
            for (auto& pending : pendingResets)
            {
                CUDA_CHECK(cudaEventDestroy(pending.complete));
            }
            pendingResets.clear();
        }

        for (cudaEvent_t event : eventPool)
        {
            CUDA_CHECK(cudaEventDestroy(event));
        }
        eventPool.clear();
    }

    py::object step(py::object actions)
    {
        releaseResetInputs();

        py::capsule capsule = toCapsule(actions, env.getStream());
        const DLManagedTensor* actTensor = capsule.get_pointer<DLManagedTensor>();
        io.setActions(actionData(actTensor));
        launchStepBody(false);

        return tensorToCapsule(io.getObsTensor());
    }

    py::object stepContinuous(py::object actions)
    {
        releaseResetInputs();

        py::capsule capsule = toCapsule(actions, env.getStream());
        const DLManagedTensor* actTensor = capsule.get_pointer<DLManagedTensor>();
        io.setContinuousActions(continuousActionData(actTensor));
        launchStepBody(true);

        return tensorToCapsule(io.getObsTensor());
    }

    py::object stepContinuousSubsteps(py::object actions, const std::vector<int>& spans)
    {
        releaseResetInputs();

        if (spans.empty())
        {
            throw py::value_error("spans must be non-empty");
        }
        int totalTicks = 0;
        for (int s : spans)
        {
            if (s < 1)
            {
                throw py::value_error("all span entries must be >= 1");
            }
            totalTicks += s;
        }
        if (totalTicks != frameskip)
        {
            throw py::value_error("sum(spans) must equal frameskip");
        }

        py::capsule capsule = toCapsule(actions, env.getStream());
        const DLManagedTensor* actTensor = capsule.get_pointer<DLManagedTensor>();
        if (!actTensor) throw py::value_error("invalid DLPack tensor");
        const DLTensor& t = actTensor->dl_tensor;
        const bool validType = t.dtype.code == kDLFloat
            && t.dtype.bits == 32 && t.dtype.lanes == 1;
        if (!validType)
        {
            throw py::type_error("substep actions must have dtype float32");
        }
        if (t.device.device_type != CARL_DL_DEVICE || t.device.device_id != 0)
        {
            throw py::value_error("substep actions must reside on GPU device 0");
        }
        const int64_t nSegs = static_cast<int64_t>(spans.size());
        if (t.ndim != 4
            || t.shape[0] != nSegs
            || t.shape[1] != env.getNSim()
            || t.shape[2] != env.getNCars()
            || t.shape[3] != ACT_PER_CAR)
        {
            throw py::value_error("substep actions must have shape [len(spans), n_sim, n_cars, 7]");
        }
        if (t.strides != nullptr)
        {
            const int64_t s3 = 1;
            const int64_t s2 = ACT_PER_CAR;
            const int64_t s1 = env.getNCars() * ACT_PER_CAR;
            const int64_t s0 = env.getNSim() * s1;
            if (t.strides[3] != s3 || t.strides[2] != s2 || t.strides[1] != s1 || t.strides[0] != s0)
            {
                throw py::value_error("substep actions must be contiguous");
            }
        }
        const float* ptr = reinterpret_cast<const float*>(
            static_cast<const char*>(t.data) + t.byte_offset);
        if (nSegs > 0)
        {
            // Ensure buffer reallocation cannot happen mid-capture
            io.setContinuousSubstepActions(ptr, static_cast<int>(nSegs));
        }
        launchSubstepBody(spans);

        return tensorToCapsule(io.getObsTensor());
    }

    void reset()
    {
        releaseResetInputs();

        ballPredFresh = false;
        pendingBallPredAdvance = 0;
        io.invalidateBallPredCache();
        env.reset();
        io.events.reset();
        io.packObs(env.getDeviceState());
        if (packState)
        {
            io.packState(env.getDeviceState());
            io.packTransitionState(env.getDeviceState(), 1);
        }
        io.packRewardsDones(env.getDeviceState(), 1);
        io.packRawMatchState(env.getDeviceState());
    }

    void resetSelected(py::object mask)
    {
        ballPredFresh = false;
        const auto selected = tensorData(mask, "mask", {env.getNSim()}, kDLBool, 8);
        const auto* maskPtr = static_cast<const bool*>(data(selected.tensor));
        io.invalidateBallPredCache(maskPtr);
        env.resetSelected(maskPtr, io.events.buffer());
        io.packRawMatchState(env.getDeviceState());
        io.packObs(env.getDeviceState());
        if (packState) io.packState(env.getDeviceState());
        retainInputs({selected.capsule});
    }

    void setCarHitboxes(py::object hitboxes)
    {
        const auto hb = tensorData(
            hitboxes, "hitboxes", {env.getNSim(), env.getNCars()}, kDLUInt, 8);
        const auto* src = static_cast<const uint8_t*>(data(hb.tensor));
        const int nTotal = env.getNSim() * env.getNCars();
        std::vector<uint8_t> hostBuf(nTotal);
        CUDA_CHECK(cudaMemcpyAsync(
            hostBuf.data(), src, nTotal * sizeof(uint8_t),
            cudaMemcpyDeviceToHost, env.getStream()));
        CUDA_CHECK(cudaStreamSynchronize(env.getStream()));
        for (int i = 0; i < nTotal; i++)
        {
            if (hostBuf[i] != HITBOX_OCTANE && hostBuf[i] != HITBOX_DOMINUS)
            {
                throw py::value_error(
                    "hitboxes entries must be HITBOX_OCTANE (0) or HITBOX_DOMINUS (1)");
            }
        }
        env.setCarHitboxes(src);
        io.primeRestoredContacts(env.getDeviceState(), nullptr, env.getNSim(), nullptr);
        retainInputs({hb.capsule});
    }

    py::object getCarHitboxes()
    {
        return tensorToCapsule(makeUInt8Tensor(env.getCarHitboxPtr(), hitboxShape, 2));
    }


    void setBall(
        py::object position,
        py::object velocity,
        py::object angularVelocity,
        py::object simulationIndices)
    {
        ballPredFresh = false;
        int nSelected = env.getNSim();
        std::optional<TensorView> selection;
        const int64_t* selected = nullptr;
        if (!simulationIndices.is_none())
        {
            selection.emplace(selectionData(simulationIndices, nSelected));
            selected = static_cast<const int64_t*>(data(selection->tensor));
            nSelected = static_cast<int>(selection->tensor.shape[0]);
        }

        const auto pos = tensorData(
            position, "position", { nSelected, 3 }, kDLFloat, 32);

        const auto vel = tensorData(
            velocity, "velocity", { nSelected, 3 }, kDLFloat, 32);

        const auto ang = tensorData(
            angularVelocity, "angular_velocity", { nSelected, 3 }, kDLFloat, 32);

        io.setBall(env.getDeviceState(),
            static_cast<const float*>(data(pos.tensor)),
            static_cast<const float*>(data(vel.tensor)),
            static_cast<const float*>(data(ang.tensor)),
            selected, nSelected);

        io.packObs(env.getDeviceState());
        io.packState(env.getDeviceState());
        io.packTransitionState(env.getDeviceState(), 1);
        std::vector<py::capsule> inputs = {pos.capsule, vel.capsule, ang.capsule};
        if (selection) inputs.push_back(selection->capsule);
        retainInputs(std::move(inputs));
    }

    void setCar(
        py::object position,
        py::object rotation,
        py::object velocity,
        py::object angularVelocity,
        py::object demoed,
        py::object boost,
        py::object internalState,
        py::object simulationIndices)
    {
        int nSelected = env.getNSim();
        std::optional<TensorView> selection;
        const int64_t* selected = nullptr;
        if (!simulationIndices.is_none())
        {
            selection.emplace(selectionData(simulationIndices, nSelected));
            selected = static_cast<const int64_t*>(data(selection->tensor));
            nSelected = static_cast<int>(selection->tensor.shape[0]);
        }

        const std::initializer_list<int64_t> vecShape = {
            nSelected, env.getNCars(), 3
        };

        const auto pos = tensorData(position, "position",
            vecShape, kDLFloat, 32);

        const auto rot = tensorData(rotation, "rotation",
            { nSelected, env.getNCars(), 4 }, kDLFloat, 32);

        const auto vel = tensorData(velocity, "velocity",
            vecShape, kDLFloat, 32);

        const auto ang = tensorData(angularVelocity, "angular_velocity",
            vecShape, kDLFloat, 32);

        py::capsule demoCapsule = toCapsule(demoed, env.getStream());
        const DLManagedTensor* demoTensor = demoCapsule.get_pointer<DLManagedTensor>();

        if (!demoTensor)
        {
            throw py::value_error("invalid DLPack tensor");
        }

        const DLTensor demo = demoTensor->dl_tensor;
        const bool byteDemoed = demo.dtype.code == kDLBool && demo.dtype.bits == 8;

        if (!byteDemoed && !(demo.dtype.code == kDLInt && demo.dtype.bits == 32))
        {
            throw py::type_error("demoed must have dtype bool or int32");
        }

        validateTensor(demo, "demoed",
            { nSelected, env.getNCars() }, demo.dtype.code, demo.dtype.bits);

        const float* boostData = nullptr;
        std::optional<TensorView> boostTensor;
        if (!boost.is_none())
        {
            boostTensor.emplace(tensorData(boost, "boost",
                { nSelected, env.getNCars() }, kDLFloat, 32));
            boostData = static_cast<const float*>(data(boostTensor->tensor));
        }

        const float* internalData = nullptr;
        std::optional<TensorView> internalTensor;
        if (!internalState.is_none())
        {
            internalTensor.emplace(tensorData(internalState, "internal_state",
                { nSelected, env.getNCars(), CAR_INTERNAL_SIZE }, kDLFloat, 32));
            internalData = static_cast<const float*>(data(internalTensor->tensor));
        }

        io.setCar(env.getDeviceState(), env.getDeviceWorkspace(), env.getDeviceArena(),
            static_cast<const float*>(data(pos.tensor)),
            static_cast<const float*>(data(rot.tensor)),
            static_cast<const float*>(data(vel.tensor)),
            static_cast<const float*>(data(ang.tensor)),
            data(demo), byteDemoed, boostData, internalData, selected, nSelected);

        io.packObs(env.getDeviceState());
        io.packState(env.getDeviceState());
        io.packTransitionState(env.getDeviceState(), 1);
        std::vector<py::capsule> inputs = {
            pos.capsule, rot.capsule, vel.capsule, ang.capsule, demoCapsule
        };
        if (selection) inputs.push_back(selection->capsule);
        if (boostTensor) inputs.push_back(boostTensor->capsule);
        if (internalTensor) inputs.push_back(internalTensor->capsule);
        retainInputs(std::move(inputs));
    }

    void applyResetState(
        py::object ballPosition,
        py::object ballVelocity,
        py::object ballAngularVelocity,
        py::object carPosition,
        py::object carRotation,
        py::object carVelocity,
        py::object carAngularVelocity,
        py::object carDemoed,
        py::object carBoost,
        py::object carInternalState,
        py::object blueScore,
        py::object orangeScore,
        py::object episodeTicks,
        py::object simulationIndices,
        py::object resetMask,
        py::object sourceIndices)
    {
        releaseResetInputs();

        if (!resetMask.is_none() && !simulationIndices.is_none())
        {
            throw py::value_error("specify reset_mask or simulation_indices, not both");
        }

        bool ordered = false;
        const auto nextOrder = [&]() {
            const bool need = !ordered;
            ordered = true;
            return need;
        };

        int nSelected = env.getNSim();
        std::optional<TensorView> selection;
        const int64_t* selected = nullptr;
        if (!simulationIndices.is_none())
        {
            selection.emplace(selectionData(simulationIndices, nSelected));
            selected = static_cast<const int64_t*>(data(selection->tensor));
            ordered = true;
        }

        const bool* mask = nullptr;
        std::optional<TensorView> maskTensor;
        if (!resetMask.is_none())
        {
            maskTensor.emplace(tensorData(resetMask, "reset_mask",
                { env.getNSim() }, kDLBool, 8, nextOrder()));
            mask = static_cast<const bool*>(data(maskTensor->tensor));
        }

        const int64_t* source = nullptr;
        std::optional<TensorView> sourceTensor;
        int64_t bankSize = nSelected;

        py::capsule ballPosCapsule = toCapsule(
            ballPosition, nextOrder() ? env.getStream() : nullptr);
        const DLManagedTensor* ballPosManaged = ballPosCapsule.get_pointer<DLManagedTensor>();
        if (!ballPosManaged) throw py::value_error("invalid DLPack tensor");
        const DLTensor ballPosTensor = ballPosManaged->dl_tensor;

        if (!sourceIndices.is_none())
        {
            sourceTensor.emplace(tensorData(sourceIndices, "source_indices",
                { nSelected }, kDLInt, 64, false));
            source = static_cast<const int64_t*>(data(sourceTensor->tensor));

            if (ballPosTensor.ndim != 2 || ballPosTensor.shape[0] < 1)
            {
                throw py::value_error("ball_position has an invalid shape");
            }
            bankSize = ballPosTensor.shape[0];
        }

        // Validate every input before submitting any state-changing kernels.
        validateTensor(ballPosTensor, "ball_position",
            { bankSize, 3 }, kDLFloat, 32);
        const TensorView ballPos = { std::move(ballPosCapsule), ballPosTensor };
        const auto ballVel = tensorData(ballVelocity, "ball_velocity",
            { bankSize, 3 }, kDLFloat, 32, false);
        const auto ballAng = tensorData(ballAngularVelocity, "ball_angular_velocity",
            { bankSize, 3 }, kDLFloat, 32, false);
        const std::initializer_list<int64_t> vecShape = {
            bankSize, env.getNCars(), 3
        };
        const auto carPos = tensorData(carPosition, "car_position",
            vecShape, kDLFloat, 32, false);
        const auto carRot = tensorData(carRotation, "car_rotation",
            { bankSize, env.getNCars(), 4 }, kDLFloat, 32, false);
        const auto carVel = tensorData(carVelocity, "car_velocity",
            vecShape, kDLFloat, 32, false);
        const auto carAng = tensorData(carAngularVelocity, "car_angular_velocity",
            vecShape, kDLFloat, 32, false);

        py::capsule demoCapsule = toCapsule(carDemoed, nullptr);
        const DLManagedTensor* demoTensor = demoCapsule.get_pointer<DLManagedTensor>();
        if (!demoTensor) throw py::value_error("invalid DLPack tensor");
        const DLTensor demo = demoTensor->dl_tensor;
        const bool byteDemoed = demo.dtype.code == kDLBool && demo.dtype.bits == 8;
        if (!byteDemoed && !(demo.dtype.code == kDLInt && demo.dtype.bits == 32))
        {
            throw py::type_error("car_demoed must have dtype bool or int32");
        }
        validateTensor(demo, "car_demoed",
            { bankSize, env.getNCars() }, demo.dtype.code, demo.dtype.bits);

        const float* boostData = nullptr;
        std::optional<TensorView> boostTensor;
        if (!carBoost.is_none())
        {
            boostTensor.emplace(tensorData(carBoost, "car_boost",
                { bankSize, env.getNCars() }, kDLFloat, 32, false));
            boostData = static_cast<const float*>(data(boostTensor->tensor));
        }
        const float* internalData = nullptr;
        std::optional<TensorView> internalTensor;
        if (!carInternalState.is_none())
        {
            internalTensor.emplace(tensorData(carInternalState, "car_internal_state",
                { bankSize, env.getNCars(), CAR_INTERNAL_SIZE }, kDLFloat, 32, false));
            internalData = static_cast<const float*>(data(internalTensor->tensor));
        }

        const bool hasMatch = !blueScore.is_none();
        if (hasMatch != !orangeScore.is_none() || hasMatch != !episodeTicks.is_none())
        {
            throw py::value_error(
                "blue_score, orange_score and episode_ticks must be supplied together");
        }
        std::optional<TensorView> blue, orange, ticks;
        if (hasMatch)
        {
            blue.emplace(tensorData(blueScore, "blue_score", { bankSize }, kDLInt, 32, false));
            orange.emplace(tensorData(orangeScore, "orange_score", { bankSize }, kDLInt, 32, false));
            ticks.emplace(tensorData(episodeTicks, "episode_ticks", { bankSize }, kDLInt, 32, false));
        }
        if (nSelected == 0) return;

        if (mask)
        {
            std::vector<py::object> inputs = {
                maskTensor->capsule, ballPos.capsule, ballVel.capsule, ballAng.capsule,
                carPos.capsule, carRot.capsule, carVel.capsule, carAng.capsule, demoCapsule
            };
            if (sourceTensor) inputs.push_back(sourceTensor->capsule);
            if (boostTensor) inputs.push_back(boostTensor->capsule);
            if (internalTensor) inputs.push_back(internalTensor->capsule);
            if (hasMatch)
            {
                inputs.push_back(blue->capsule);
                inputs.push_back(orange->capsule);
                inputs.push_back(ticks->capsule);
            }

            pendingResets.push_back({ std::move(inputs), acquireEvent() });
        }

        const int bankCount = static_cast<int>(bankSize);

        io.resetBoostPads(env.getDeviceState(), selected, nSelected, mask);
        io.setBall(env.getDeviceState(),
            static_cast<const float*>(data(ballPos.tensor)),
            static_cast<const float*>(data(ballVel.tensor)),
            static_cast<const float*>(data(ballAng.tensor)),
            selected, nSelected, mask, false, source, bankCount);
        // setCar installs all poses before reconstructing suspension contacts,
        // including rays against other restored cars. It also clears touch history.
        io.setCar(env.getDeviceState(), env.getDeviceWorkspace(), env.getDeviceArena(),
            static_cast<const float*>(data(carPos.tensor)),
            static_cast<const float*>(data(carRot.tensor)),
            static_cast<const float*>(data(carVel.tensor)),
            static_cast<const float*>(data(carAng.tensor)),
            data(demo), byteDemoed, boostData, internalData,
            selected, nSelected, mask, source, bankCount);
        if (hasMatch)
        {
            io.setMatchState(env.getDeviceState(),
                static_cast<const int32_t*>(data(blue->tensor)),
                static_cast<const int32_t*>(data(orange->tensor)),
                static_cast<const int32_t*>(data(ticks->tensor)),
                selected, nSelected, mask, source, bankCount);
        }

        // Current outputs only: terminal successors/rewards/dones belong to step().
        ballPredFresh = false;
        if (!selected)
        {
            io.invalidateBallPredCache(mask);
        }
        io.packObs(env.getDeviceState(), mask);
        if (packState) io.packState(env.getDeviceState(), mask);
        io.packRawMatchState(env.getDeviceState(), mask);

        if (mask)
        {
            CUDA_CHECK(cudaEventRecord(pendingResets.back().complete, env.getStream()));
        }
        else
        {
            CUDA_CHECK(cudaStreamSynchronize(env.getStream()));
            for (auto& pending : pendingResets)
            {
                eventPool.push_back(pending.complete);
            }
            pendingResets.clear();
        }
    }

    template<bool restore, int Cars>
    void replay(py::object indices, py::object buffer)
    {
        if (!env.hasTeamSize(Cars / 2)) throw py::value_error("replay format does not match team sizes");
        int count = 0;
        auto ids = selectionData(indices, count);
        auto rows = tensorData(buffer, "replay snapshot", {count, replayWords<Cars>}, kDLInt, 32);
        if (!count) return;
        // Snapshot rows are opaque native state. Keep both buffers alive and
        // reject ambiguous writes when several rows target the same simulation.
        const auto* selected = static_cast<const int64_t*>(data(ids.tensor));
        std::vector<int64_t> lanes(count);
        CUDA_CHECK(cudaMemcpyAsync(lanes.data(), selected, count * sizeof(int64_t),
                                   CARL_DToH, env.getStream()));
        CUDA_CHECK(cudaStreamSynchronize(env.getStream()));
        std::sort(lanes.begin(), lanes.end());
        if (lanes.front() < 0 || lanes.back() >= env.getNSim()
            || std::adjacent_find(lanes.begin(), lanes.end()) != lanes.end())
            throw py::value_error("replay lanes must be unique and in range");
        auto* bytes = static_cast<const char*>(data(rows.tensor));
        if (reinterpret_cast<uintptr_t>(bytes) % alignof(TeamReplayLane<Cars>))
            throw py::value_error("unaligned replay snapshot");
        transferReplay<restore><<<(count + 31) / 32, 32, 0, env.getStream()>>>(
            env.getDeviceState(), env.getDeviceWorkspace(),
            static_cast<const int64_t*>(data(ids.tensor)),
            reinterpret_cast<TeamReplayLane<Cars>*>(const_cast<char*>(bytes)), count);
        CUDA_CHECK(cudaGetLastError());
        if constexpr (restore) {
            ballPredFresh = false;
            io.invalidateBallPredCache();
            io.packObs(env.getDeviceState());
            io.packState(env.getDeviceState());
            io.packRawMatchState(env.getDeviceState());
        }
        CUDA_CHECK(cudaStreamSynchronize(env.getStream()));
    }

    void setMatchState(py::object blueScore, py::object orangeScore,
                       py::object episodeTicks, py::object simulationIndices)
    {
        int nSelected = env.getNSim();
        std::optional<TensorView> selection;
        const int64_t* selected = nullptr;
        if (!simulationIndices.is_none())
        {
            selection.emplace(selectionData(simulationIndices, nSelected));
            selected = static_cast<const int64_t*>(data(selection->tensor));
            nSelected = static_cast<int>(selection->tensor.shape[0]);
        }
        const auto blue = tensorData(blueScore, "blue_score",
            { nSelected }, kDLInt, 32);
        const auto orange = tensorData(orangeScore, "orange_score",
            { nSelected }, kDLInt, 32);
        const auto ticks = tensorData(episodeTicks, "episode_ticks",
            { nSelected }, kDLInt, 32);
        io.setMatchState(env.getDeviceState(),
            static_cast<const int32_t*>(data(blue.tensor)),
            static_cast<const int32_t*>(data(orange.tensor)),
            static_cast<const int32_t*>(data(ticks.tensor)), selected, nSelected);

        std::vector<py::capsule> inputs = {blue.capsule, orange.capsule, ticks.capsule};
        if (selection) inputs.push_back(selection->capsule);
        retainInputs(std::move(inputs));
    }

    void resetBoostPads(py::object simulationIndices)
    {
        int nSelected = env.getNSim();
        std::optional<TensorView> selection;
        const int64_t* selected = nullptr;
        if (!simulationIndices.is_none())
        {
            selection.emplace(selectionData(simulationIndices, nSelected));
            selected = static_cast<const int64_t*>(data(selection->tensor));
            nSelected = static_cast<int>(selection->tensor.shape[0]);
        }

        io.resetBoostPads(env.getDeviceState(), selected, nSelected);
        if (selection) retainInputs({selection->capsule});
    }

    py::object getObs()
    {
        return tensorToCapsule(io.getObsTensor());
    }

    py::object getTransitionObs()
    {
        return tensorToCapsule(io.getTransitionObsTensor());
    }

    py::object getBallPrediction()
    {
        if (!ballPredFresh)
        {
            io.packBallPred(env.getDeviceState(), env.getDeviceArena(), frameskip, nullptr, pendingBallPredAdvance);
            pendingBallPredAdvance = 0;
            ballPredFresh = true;
        }
        return tensorToCapsule(io.getBallPredTensor());
    }

    py::object getTransitionBallPrediction()
    {
        if (!ballPrediction)
        {
            throw py::value_error("ball_prediction must be enabled to read transition ball predictions");
        }
        return tensorToCapsule(io.getTransitionBallPredTensor());
    }

    bool getBallPredictionCache() const
    {
        return io.getHoopsBallPredCacheEnabled();
    }

    void setBallPredictionCache(bool enabled)
    {
        ballPredFresh = false;
        io.setHoopsBallPredCacheEnabled(enabled);
        destroyStepGraphs();
    }

    py::tuple getBallPredictionCacheStats() const
    {
        uint64_t checks = 0;
        uint64_t hits = 0;
        io.getHoopsBallPredCacheStats(checks, hits);
        return py::make_tuple(checks, hits);
    }

    void resetBallPredictionCacheStats()
    {
        io.resetHoopsBallPredCacheStats();
    }

    py::object getState()
    {
        return tensorToCapsule(io.getStateTensor());
    }

    py::object getTransitionState()
    {
        return tensorToCapsule(io.getTransitionStateTensor());
    }

    py::object getRewards()
    {
        return tensorToCapsule(io.getRewardsTensor());
    }

    py::object getDones()
    {
        return tensorToCapsule(io.getDonesTensor());
    }

    EventState& getEvents() { return io.events; }

    py::object getScoreDifference()
    {
        return tensorToCapsule(io.getScoreDifferenceTensor());
    }

    py::object getEpisodeTicks()
    {
        return tensorToCapsule(io.getEpisodeTicksTensor());
    }

    py::object getTransitionScoreDifference()
    {
        return tensorToCapsule(io.getTransitionScoreDifferenceTensor());
    }

    py::object getTransitionEpisodeTicks()
    {
        return tensorToCapsule(io.getTransitionEpisodeTicksTensor());
    }

    py::object getOvertime() { return tensorToCapsule(io.getOvertimeTensor()); }
    py::object getTransitionOvertime() { return tensorToCapsule(io.getTransitionOvertimeTensor()); }
    py::object getTransitionCarTouches() { return tensorToCapsule(io.getTransitionCarTouchesTensor()); }

    int getObsDim() const { return io.getObsDim(); }
    int getActDim() const { return io.getActDim(); }
    int getNSim()   const { return env.getNSim();  }
    int getNCars()  const { return env.getNCars(); }
    int getNBoostPads() const { return env.getNBoostPads(); }
    std::string getGameMode() const { return gameModeName(env.getGameMode()); }
    py::tuple getBoostPadPositions() const
    {
        const GameMode mode = env.getGameMode();
        const int nPads = env.getNBoostPads();
        py::tuple positions(nPads);
        for (int pad = 0; pad < nPads; pad++)
        {
            const Vec3 pos = getBoostPad(mode, pad).pos;
            positions[pad] = py::make_tuple(pos.x, pos.y, pos.z);
        }
        return positions;
    }
    py::tuple getBallPredictionTicks() const
    {
        const BallPredHorizons h = io.getBallPredHorizons(frameskip);
        py::tuple out(BALL_PRED_COUNT);
        for (int i = 0; i < BALL_PRED_COUNT; i++) out[i] = h.ticks[i];
        return out;
    }
    uintptr_t getStream() const
    {
        return reinterpret_cast<uintptr_t>(env.getStream());
    }

    py::list getActionNvec() const
    {
        py::list cars;
        for (int c = 0; c < env.getNCars(); c++)
        {
            py::list nvec;
            for (int n : ACTION_NVECS) nvec.append(n);
            cars.append(nvec);
        }
        return cars;
    }

    void setMaxTicks(int ticks)
    {
        if (ticks < 1)
        {
            throw py::value_error("max_ticks must be at least 1");
        }
        io.setMaxTicks(ticks);
        destroyStepGraphs();
    }

    void setNoTouchTimeoutTicks(int ticks)
    {
        if (ticks < 0)
        {
            throw py::value_error("no_touch_timeout_ticks must be non-negative");
        }
        io.setNoTouchTimeoutTicks(ticks);
        destroyStepGraphs();
    }

    void setOvertimeTimeoutTicks(int ticks)
    {
        if (ticks < 1)
        {
            throw py::value_error("overtime_timeout_ticks must be at least 1");
        }
        io.setOvertimeTimeoutTicks(ticks);
        destroyStepGraphs();
    }

    int getFrameskip() const { return frameskip; }

    void setFrameskip(int ticks)
    {
        if (ticks < 1)
        {
            throw py::value_error("frameskip must be at least 1");
        }
        io.events.resize(ticks);
        frameskip = ticks;
        ballPredFresh = false;
        destroyStepGraphs();
    }

    bool getPackState() const { return packState; }

    void setPackState(bool enabled)
    {
        if (packState == enabled) return;
        packState = enabled;
        destroyStepGraphs();
        if (enabled)
        {
            io.packState(env.getDeviceState());
            io.packTransitionState(env.getDeviceState(), 1);
        }
    }

    bool getTransitionObsDoneOnly() const { return transitionObsDoneOnly; }

    void setTransitionObsDoneOnly(bool enabled)
    {
        if (transitionObsDoneOnly == enabled) return;
        transitionObsDoneOnly = enabled;
        destroyStepGraphs();
    }
};

PYBIND11_MODULE(_carl, m)
{
    m.doc() = "CARL: CUDA Rocket League simulation";

    const int actionFields = ACT_PER_CAR;
    py::tuple actionNvec(actionFields);
    py::tuple continuousLow(actionFields);
    py::tuple continuousHigh(actionFields);

    for (int field = 0; field < ACT_PER_CAR; field++)
    {
        actionNvec[field] = ACTION_NVECS[field];
        continuousLow[field] = CONTINUOUS_ACTION_LOW[field];
        continuousHigh[field] = CONTINUOUS_ACTION_MAX;
    }

    m.attr("ACTION_NVECS") = actionNvec;
    m.attr("ACTION_LOGITS") = ACTION_LOGITS;
    m.attr("CONTINUOUS_ACTION_LOW") = continuousLow;
    m.attr("CONTINUOUS_ACTION_HIGH") = continuousHigh;

    const auto nonNeutralLogits = [](ActionField field)
    {
        const int start = actionLogitOffset(field);
        return py::slice(py::int_(start + ACT_NON_NEUTRAL),
                         py::int_(start + ACTION_NVECS[field]), py::none());
    };

    const auto activeLogit = [](ActionField field)
    {
        return actionLogitOffset(field) + ACT_NON_NEUTRAL;
    };

    m.attr("ACTION_PITCH_LOGITS") = nonNeutralLogits(ACT_VERTICAL);
    m.attr("ACTION_AIR_ROLL_LOGITS") = nonNeutralLogits(ACT_AIR_ROLL);
    m.attr("ACTION_POWERSLIDE_LOGIT") = activeLogit(ACT_POWERSLIDE);
    m.attr("ACTION_BOOST_LOGIT") = activeLogit(ACT_BOOST);
    m.attr("ACTION_JUMP_LOGIT") = activeLogit(ACT_JUMP);

    m.attr("OBS_VECTOR_SIZE") = OBS_VECTOR_SIZE;
    m.attr("OBS_POS") = static_cast<int>(OBS_POS);
    m.attr("OBS_VEL") = static_cast<int>(OBS_VEL);
    m.attr("OBS_ANG") = static_cast<int>(OBS_ANG);
    m.attr("OBS_FORWARD") = static_cast<int>(OBS_FORWARD);
    m.attr("OBS_UP") = static_cast<int>(OBS_UP);
    m.attr("OBS_BOOST") = static_cast<int>(OBS_BOOST);
    m.attr("OBS_ON_GROUND") = static_cast<int>(OBS_ON_GROUND);
    m.attr("OBS_DEMOED") = static_cast<int>(OBS_DEMOED);
    m.attr("OBS_HAS_FLIPPED") = static_cast<int>(OBS_HAS_FLIPPED);
    m.attr("OBS_HAS_DOUBLE_JUMPED") = static_cast<int>(OBS_HAS_DOUBLE_JUMPED);
    m.attr("OBS_IS_BOOSTING") = static_cast<int>(OBS_IS_BOOSTING);
    m.attr("STATE_BALL_TOUCH") = static_cast<int>(STATE_BALL_TOUCH);
    m.attr("OBS_BALL") = OBS_BALL;
    m.attr("OBS_PER_CAR") = OBS_PER_CAR;
    m.attr("STATE_PER_CAR") = STATE_PER_CAR;
    m.attr("NUM_BOOST_PADS") = NUM_BOOST_PADS;
    m.attr("OBS_BOOST_PADS") = OBS_BOOST_PADS;
    m.attr("HOOPS_NUM_BOOST_PADS") = HOOPS_NUM_BOOST_PADS;
    m.attr("HOOPS_OBS_BOOST_PADS") = HOOPS_OBS_BOOST_PADS;
    m.attr("GAME_MODE_SOCCAR") = static_cast<int>(GAME_MODE_SOCCAR);
    m.attr("GAME_MODE_HOOPS") = static_cast<int>(GAME_MODE_HOOPS);
    m.attr("OBS_RELATIVE_EGO_BALL") = OBS_RELATIVE_EGO_BALL;
    m.attr("OBS_RELATIVE_PER_OTHER_CAR") = OBS_RELATIVE_PER_OTHER_CAR;
    m.attr("OBS_RELATIVE_GOALS") = OBS_RELATIVE_GOALS;
    m.attr("OBS_EGO_DODGE") = OBS_EGO_DODGE;
    m.attr("OBS_EGO_BOOST_INDEX") = OBS_BALL + OBS_BOOST;
    m.attr("OBS_EGO_ON_GROUND_INDEX") = OBS_BALL + OBS_ON_GROUND;
    m.attr("OBS_EGO_FLIP_INDEX") = OBS_EGO_FLIP_INDEX;
    m.attr("OBS_EGO_CONTROLLER") = OBS_EGO_CONTROLLER;
    m.attr("OBS_PREVIOUS_CONTROLS") = OBS_PREVIOUS_CONTROLS;
    m.attr("OBS_CONTROLLER_VERSION") = OBS_CONTROLLER_VERSION;
    m.attr("REPLAY_1V1_VERSION") = 1;
    m.attr("REPLAY_1V1_WORDS") = replayWords<2>;
    m.attr("REPLAY_2V2_VERSION") = 1;
    m.attr("REPLAY_2V2_WORDS") = replayWords<4>;
    m.attr("REPLAY_3V3_VERSION") = 1;
    m.attr("REPLAY_3V3_WORDS") = replayWords<6>;
    m.attr("CAR_INTERNAL_SIZE") = static_cast<int>(CAR_INTERNAL_SIZE);
    m.attr("OBS_EGO_DODGE_TIME_INDEX") = OBS_EGO_DODGE_TIME_INDEX;
    m.attr("BALL_PRED_COUNT") = BALL_PRED_COUNT;
    m.attr("BALL_PRED_DIM") = BALL_PRED_DIM;

    m.attr("EVENT_BALL_TOUCH") = static_cast<int>(EVENT_BALL_TOUCH);
    m.attr("EVENT_JUMP") = static_cast<int>(EVENT_JUMP);
    m.attr("EVENT_DOUBLE_JUMP") = static_cast<int>(EVENT_DOUBLE_JUMP);
    m.attr("EVENT_DODGE") = static_cast<int>(EVENT_DODGE);
    m.attr("EVENT_CONTACT_SURFACE") = static_cast<int>(EVENT_CONTACT_SURFACE);
    m.attr("EVENT_FLIP_RESET") = static_cast<int>(EVENT_FLIP_RESET);
    m.attr("EVENT_DEMOED") = static_cast<int>(EVENT_DEMOED);
    m.attr("EVENT_GOAL") = static_cast<int>(EVENT_GOAL);
    m.attr("EVENT_CEILING_BODY_CONTACT") = static_cast<int>(EVENT_CEILING_BODY_CONTACT);
    m.attr("EVENT_LEAVE_SURFACE") = static_cast<int>(EVENT_LEAVE_SURFACE);
    m.attr("EVENT_BALL_ACCELERATES") = static_cast<int>(EVENT_BALL_ACCELERATES);
    m.attr("ARENA_FLOOR") = static_cast<int>(ARENA_FLOOR);
    m.attr("ARENA_SIDE_WALL") = static_cast<int>(ARENA_SIDE_WALL);
    m.attr("ARENA_BACK_WALL") = static_cast<int>(ARENA_BACK_WALL);
    m.attr("ARENA_CEILING") = static_cast<int>(ARENA_CEILING);
    m.attr("ARENA_OTHER") = static_cast<int>(ARENA_OTHER);
    m.attr("TOUCH_FRONT") = static_cast<int>(TOUCH_FRONT);
    m.attr("TOUCH_REAR") = static_cast<int>(TOUCH_REAR);
    m.attr("TOUCH_LEFT") = static_cast<int>(TOUCH_LEFT);
    m.attr("TOUCH_RIGHT") = static_cast<int>(TOUCH_RIGHT);
    m.attr("TOUCH_ROOF") = static_cast<int>(TOUCH_ROOF);
    m.attr("TOUCH_UNDERSIDE") = static_cast<int>(TOUCH_UNDERSIDE);

    m.attr("PHYS_TICKS_PER_SECOND") = PHYS_TICKS_PER_SECOND;
    m.attr("PHYS_DT") = PHYS_DT;
    m.attr("DOUBLEJUMP_MAX_DELAY") = DOUBLEJUMP_MAX_DELAY;
    m.attr("REGULATION_TICKS") = REGULATION_TICKS;
    m.attr("OBS_POSITION_SCALE") = py::make_tuple(
        OBS_POSITION_SCALE.x, OBS_POSITION_SCALE.y, OBS_POSITION_SCALE.z);
    m.attr("BALL_MAX_SPEED") = BALL_MAX_SPEED;
    m.attr("BALL_MAX_ANG_SPEED") = BALL_MAX_ANG_SPEED;
    m.attr("CAR_MAX_SPEED") = CAR_MAX_SPEED;
    m.attr("CAR_MAX_ANG_SPEED") = CAR_MAX_ANG_SPEED;
    m.attr("CAR_REST_Z") = CAR_REST_Z;
    m.attr("HITBOX_OCTANE") = static_cast<int>(HITBOX_OCTANE);
    m.attr("HITBOX_DOMINUS") = static_cast<int>(HITBOX_DOMINUS);
    m.attr("BALL_REST_Z") = BALL_REST_Z;
    m.attr("BALL_KICKOFF_Z") = BALL_KICKOFF_Z;
    m.attr("BALL_RADIUS") = BALL_RADIUS;
    m.attr("HOOPS_BALL_REST_Z") = HOOPS_BALL_REST_Z;
    m.attr("HOOPS_BALL_KICKOFF_Z") = HOOPS_BALL_KICKOFF_Z;
    m.attr("HOOPS_BALL_RADIUS") = HOOPS_BALL_RADIUS;
    m.attr("ARENA_MIN") = py::make_tuple(ARENA_MIN.x, ARENA_MIN.y, ARENA_MIN.z);
    m.attr("ARENA_MAX") = py::make_tuple(ARENA_MAX.x, ARENA_MAX.y, ARENA_MAX.z);
    m.attr("HOOPS_ARENA_MIN") = py::make_tuple(HOOPS_ARENA_MIN.x, HOOPS_ARENA_MIN.y, HOOPS_ARENA_MIN.z);
    m.attr("HOOPS_ARENA_MAX") = py::make_tuple(HOOPS_ARENA_MAX.x, HOOPS_ARENA_MAX.y, HOOPS_ARENA_MAX.z);
    m.attr("HOOPS_OBS_POSITION_SCALE") = py::make_tuple(
        HOOPS_OBS_POSITION_SCALE.x, HOOPS_OBS_POSITION_SCALE.y, HOOPS_OBS_POSITION_SCALE.z);
    m.attr("SOCCAR_SIDE_WALL") = SOCCAR_SIDE_WALL;
    m.attr("SOCCAR_BACK_WALL") = SOCCAR_BACK_WALL;
    m.attr("SOCCAR_CEILING") = SOCCAR_CEILING;
    m.attr("HOOPS_SIDE_WALL") = HOOPS_SIDE_WALL;
    m.attr("HOOPS_BACK_WALL") = HOOPS_BACK_WALL;
    m.attr("HOOPS_CEILING") = HOOPS_CEILING;
    m.attr("CAR_INTERNAL_SIZE") = static_cast<int>(CAR_INTERNAL_SIZE);
    m.attr("CAR_INT_ON_GROUND") = static_cast<int>(CAR_INT_ON_GROUND);
    m.attr("BOOST_MAX") = BOOST_MAX;

    py::tuple boostPadPositions(NUM_BOOST_PADS);
    for (int pad = 0; pad < NUM_BOOST_PADS; pad++)
    {
        const Vec3& pos = BOOST_PADS[pad].pos;
        boostPadPositions[pad] = py::make_tuple(pos.x, pos.y, pos.z);
    }
    m.attr("BOOST_PAD_POSITIONS") = boostPadPositions;

    py::tuple hoopsBoostPadPositions(HOOPS_NUM_BOOST_PADS);
    for (int pad = 0; pad < HOOPS_NUM_BOOST_PADS; pad++)
    {
        const Vec3& pos = HOOPS_BOOST_PADS[pad].pos;
        hoopsBoostPadPositions[pad] = py::make_tuple(pos.x, pos.y, pos.z);
    }
    m.attr("HOOPS_BOOST_PAD_POSITIONS") = hoopsBoostPadPositions;

    py::class_<EventState>(m, "EventState")
        .def("acquire", &EventState::acquire, py::arg("stream"))
        .def_property_readonly("enabled", &EventState::enabled)
        .def_property_readonly("touches_enabled", &EventState::touchesEnabled)
        .def("get_car_flags", [](EventState& e) {
            return eventTensor(e.carFlags, e.carShape, 2);
        })
        .def("get_car_surface_contacted", [](EventState& e) {
            return eventTensor(e.carSurfaceContacted, e.carShape, 2);
        })
        .def("get_car_surface_left", [](EventState& e) {
            return eventTensor(e.carSurfaceLeft, e.carShape, 2);
        })
        .def("get_ball_flags", [](EventState& e) {
            return eventTensor(e.ballFlags, e.ballShape, 1);
        })
        .def("get_ball_surface_entered", [](EventState& e) {
            return eventTensor(e.ballSurfaceEntered, e.ballShape, 1);
        })
        .def("get_ball_surface_left", [](EventState& e) {
            return eventTensor(e.ballSurfaceLeft, e.ballShape, 1);
        })
        .def("get_goal_side", [](EventState& e) {
            return eventTensor(e.goalSide, e.ballShape, 1);
        })
        .def("get_ball_speed_change", [](EventState& e) {
            return eventTensor(e.ballSpeedChange, e.ballShape, 1);
        })
        .def("get_ball_touch_surfaces", [](EventState& e) {
            return eventTensor(e.touchSurfaces, e.carShape, 2);
        })
        .def("get_ball_touch_tick_surfaces", [](EventState& e) {
            return eventTensor(e.touchTickSurfaces, e.touchTickShape, 3);
        })
        .def("get_ball_touch_tick_speed", [](EventState& e) {
            return eventTensor(e.touchTickSpeed, e.touchTickShape, 3);
        })
        .def("get_ball_touch_tick_speed_before", [](EventState& e) {
            return eventTensor(e.touchTickSpeedBefore, e.touchTickShape, 3);
        });

    py::class_<EnvWrapper>(m, "Env")
        .def(py::init<int, int, int, int, int, bool, bool, bool, bool, bool, bool, bool, py::object, py::object, bool, bool, bool, py::object, py::object>(),
             py::arg("n_sim"), py::arg("n_blue"),
             py::arg("n_orange"), py::arg("seed"),
             py::arg("frameskip") = 1,
             py::arg("invert_orange") = true,
             py::arg("normalize") = false,
             py::arg("previous_controls") = false,
             py::arg("capture_ball_touches") = false,
             py::arg("capture_events") = false,
             py::arg("boost_pad_timers") = false,
             py::arg("ball_prediction") = false,
             py::arg("game_mode") = "soccar",
             py::arg("ball_prediction_ticks") = py::none(),
             py::arg("pack_state") = true,
             py::arg("transition_obs_done_only") = false,
             py::arg("transition_ball_prediction") = true,
             py::arg("blue_hitbox") = "octane",
             py::arg("orange_hitbox") = "octane")
        .def_property_readonly("events", &EnvWrapper::getEvents,
             py::return_value_policy::reference_internal)

        .def("step",  &EnvWrapper::step, py::arg("actions"))
        .def("step_continuous", &EnvWrapper::stepContinuous, py::arg("actions"))
        .def("step_continuous_substeps", &EnvWrapper::stepContinuousSubsteps,
             py::arg("actions"), py::arg("spans"))
        .def("reset", &EnvWrapper::reset)
        .def("reset_selected", &EnvWrapper::resetSelected, py::arg("mask"))
        .def("set_car_hitboxes", &EnvWrapper::setCarHitboxes, py::arg("hitboxes"))
        .def("get_car_hitboxes", &EnvWrapper::getCarHitboxes)

        .def("apply_reset_state", &EnvWrapper::applyResetState,
             py::arg("ball_position"),
             py::arg("ball_velocity"),
             py::arg("ball_angular_velocity"),
             py::arg("car_position"),
             py::arg("car_rotation"),
             py::arg("car_velocity"),
             py::arg("car_angular_velocity"),
             py::arg("car_demoed"),
             py::arg("car_boost") = py::none(),
             py::arg("car_internal_state") = py::none(),
             py::arg("blue_score") = py::none(),
             py::arg("orange_score") = py::none(),
             py::arg("episode_ticks") = py::none(),
             py::arg("simulation_indices") = py::none(),
             py::arg("reset_mask") = py::none(),
             py::arg("source_indices") = py::none())

        .def("set_ball", &EnvWrapper::setBall,
             py::arg("position"),
             py::arg("velocity"),
             py::arg("angular_velocity"),
             py::arg("simulation_indices") = py::none())
        .def("set_car", &EnvWrapper::setCar,
             py::arg("position"),
             py::arg("rotation"),
             py::arg("velocity"),
             py::arg("angular_velocity"),
             py::arg("demoed"),
             py::arg("boost") = py::none(),
             py::arg("internal_state") = py::none(),
             py::arg("simulation_indices") = py::none())

        .def("capture_replay_1v1", &EnvWrapper::replay<false, 2>)
        .def("restore_replay_1v1", &EnvWrapper::replay<true, 2>)
        .def("capture_replay_2v2", &EnvWrapper::replay<false, 4>)
        .def("restore_replay_2v2", &EnvWrapper::replay<true, 4>)
        .def("capture_replay_3v3", &EnvWrapper::replay<false, 6>)
        .def("restore_replay_3v3", &EnvWrapper::replay<true, 6>)
        .def("get_obs",              &EnvWrapper::getObs)
        .def("get_transition_obs",   &EnvWrapper::getTransitionObs)
        .def("get_ball_prediction",  &EnvWrapper::getBallPrediction)
        .def("get_transition_ball_prediction", &EnvWrapper::getTransitionBallPrediction)
        .def("get_state",            &EnvWrapper::getState)
        .def("get_transition_state", &EnvWrapper::getTransitionState)
        .def("get_rewards",          &EnvWrapper::getRewards)
        .def("get_dones",            &EnvWrapper::getDones)
        .def("set_match_state",      &EnvWrapper::setMatchState,
              py::arg("blue_score"), py::arg("orange_score"),
              py::arg("episode_ticks"), py::arg("simulation_indices") = py::none())
        .def("reset_boost_pads", &EnvWrapper::resetBoostPads,
             py::arg("simulation_indices") = py::none())

        .def("get_score_difference",            &EnvWrapper::getScoreDifference)
        .def("get_episode_ticks",               &EnvWrapper::getEpisodeTicks)
        .def("get_transition_score_difference", &EnvWrapper::getTransitionScoreDifference)
        .def("get_transition_episode_ticks",    &EnvWrapper::getTransitionEpisodeTicks)
        .def("get_overtime",                    &EnvWrapper::getOvertime)
        .def("get_transition_overtime",         &EnvWrapper::getTransitionOvertime)
        .def("get_transition_car_touches",      &EnvWrapper::getTransitionCarTouches)

        .def_property("max_ticks", nullptr, &EnvWrapper::setMaxTicks)
        .def_property("overtime_timeout_ticks", nullptr,
                      &EnvWrapper::setOvertimeTimeoutTicks)
        .def_property("no_touch_timeout_ticks", nullptr,
                      &EnvWrapper::setNoTouchTimeoutTicks)
        .def_property("frameskip", &EnvWrapper::getFrameskip,
                      &EnvWrapper::setFrameskip)
        .def_property("ball_prediction_cache", &EnvWrapper::getBallPredictionCache,
                      &EnvWrapper::setBallPredictionCache)
        .def("ball_prediction_cache_stats", &EnvWrapper::getBallPredictionCacheStats)
        .def("reset_ball_prediction_cache_stats", &EnvWrapper::resetBallPredictionCacheStats)
        .def_property("pack_state", &EnvWrapper::getPackState,
                      &EnvWrapper::setPackState)
        .def_property("transition_obs_done_only",
                      &EnvWrapper::getTransitionObsDoneOnly,
                      &EnvWrapper::setTransitionObsDoneOnly)

        .def_property_readonly("obs_dim",     &EnvWrapper::getObsDim)
        .def_property_readonly("act_dim",     &EnvWrapper::getActDim)
        .def_property_readonly("action_nvec", &EnvWrapper::getActionNvec)
        .def_property_readonly("n_sim",       &EnvWrapper::getNSim)
        .def_property_readonly("n_cars",      &EnvWrapper::getNCars)
        .def_property_readonly("game_mode",   &EnvWrapper::getGameMode)
        .def_property_readonly("num_boost_pads", &EnvWrapper::getNBoostPads)
        .def_property_readonly("boost_pad_positions", &EnvWrapper::getBoostPadPositions)
        .def_property_readonly("ball_prediction_ticks", &EnvWrapper::getBallPredictionTicks)
        .def_property_readonly("stream",      &EnvWrapper::getStream);
}
