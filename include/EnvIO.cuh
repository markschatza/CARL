#pragma once

#include "EventState.cuh"
#include "Cuda/DLPack.h"
#include "Cuda/KernelConfig.cuh"
#include "State/Events.cuh"
#include "State/GameState.cuh"
#include "State/Workspace.cuh"

constexpr int BALL_PRED_COUNT = 5;
constexpr int BALL_PRED_DIM = BALL_PRED_COUNT * 6;

struct BallPredHorizons
{
    int ticks[BALL_PRED_COUNT];
};

struct ArenaMesh;

// --- DLPack capsule helpers ---

DLManagedTensor* makeFloatTensor(
    void* data,
    int64_t* shape,
    int ndim,
    int deviceId = 0);

DLManagedTensor* makeIntTensor(
    void* data,
    int64_t* shape,
    int ndim,
    int deviceId = 0);

DLManagedTensor* makeBoolTensor(
    void* data,
    int64_t* shape,
    int ndim,
    int deviceId = 0);

DLManagedTensor* makeUInt8Tensor(
    void* data,
    int64_t* shape,
    int ndim,
    int deviceId = 0);

// --- EnvIO ---

// Owns device I/O buffers - DLPack accessors return non-owning views
class EnvIO
{
private:
    float* d_obs = nullptr;
    float* d_transitionObs = nullptr;
    float* d_state = nullptr;
    float* d_transitionState = nullptr;
    float* d_rewards = nullptr;
    bool*  d_dones = nullptr;
    int*   d_scoreDifference = nullptr;
    int*   d_episodeTicks = nullptr;
    int*   d_transitionScoreDifference = nullptr;
    int*   d_transitionEpisodeTicks = nullptr;
    bool*  d_overtime = nullptr;
    bool*  d_transitionOvertime = nullptr;
    bool*  d_transitionCarTouches = nullptr;

    DiscreteControls* d_actions = nullptr;
    ContinuousControls* d_continuousActions = nullptr;
    ContinuousControls* d_substepActions = nullptr;
    int substepActionSegs = 0;

    float*   d_ballPred = nullptr;
    float*   d_transitionBallPred = nullptr;
    Vec3*    d_bpPosBT = nullptr;
    Vec3*    d_bpVelBT = nullptr;
    bool     ballPredAllocated = false;

    Vec3*               d_hoopsCachePosBT = nullptr;
    Vec3*               d_hoopsCacheVelBT = nullptr;
    Vec3*               d_hoopsCacheAng = nullptr;
    uint8_t*            d_hoopsCacheLaunch = nullptr;
    int*                d_hoopsCacheOffset = nullptr;
    uint8_t*            d_hoopsCacheValid = nullptr;
    int*                d_hoopsDirtyIndices = nullptr;
    int*                d_hoopsDirtyCount = nullptr;
    unsigned long long* d_hoopsCacheStats = nullptr;
    int                 hoopsCacheLen = 0;
    int                 hoopsCacheMaxTick = 0;
    int                 hoopsCacheStride = 1;
    bool                hoopsCacheAllocated = false;
    bool                hoopsBallPredCacheEnabled = true;

    int64_t obsShape[3];
    int64_t ballPredShape[3];
    int64_t stateShape[2];
    int64_t actShape[3];
    int64_t rewardShape[1];
    int64_t doneShape[1];
    int64_t carTouchShape[2];

    void ensureBallPredAllocated();
    void ensureHoopsCacheAllocated(int maxTick, int stride);
    void freeHoopsCache();
    void packBallPredHoopsCached(
        GameState* d_state,
        ArenaMesh* d_arena,
        const BallPredHorizons& horizons,
        float* d_out,
        const bool* activeMask,
        int advanceTicks);

    int  nSim;
    int  nCars;
    GameMode gameMode;
    int  nBoostPads;
    int  obsDim;
    int  stateDim;
    int  actDim;
    int  maxTicks = REGULATION_TICKS;
    int  overtimeTimeoutTicks = REGULATION_TICKS;
    int  noTouchTimeoutTicks = 0;
    bool invertOrange;
    bool normalize;
    bool previousControls;
    bool boostPadTimers;
    BallPredHorizons ballPredHorizons;
    bool customBallPredHorizons = false;

    cudaStream_t stream;
    KernelConfig perSimConfig;
    KernelConfig perAgentConfig;

    KernelConfig packObsConfig;
    KernelConfig packStateConfig;

public:
    EventState events;

    EnvIO(
        int nSim,
        int nCars,
        cudaStream_t stream,
        bool invertOrange,
        bool normalize,
        bool previousControls = false,
        int frameskip = 1,
        bool captureBallTouches = false,
        bool captureEvents = false,
        bool boostPadTimers = false,
        GameMode gameMode = GAME_MODE_SOCCAR);
    ~EnvIO();

    // Pack state into observation buffer
    void packObs(GameState* d_state, const bool* resetMask = nullptr);
    void packTransitionObs(GameState* d_state, const bool* mask = nullptr);
    void ensureBallPredReady(int frameskip);
    void packBallPred(
        GameState* d_state,
        ArenaMesh* d_arena,
        int frameskip,
        const bool* activeMask = nullptr,
        int advanceTicks = 0);
    void packTransitionBallPred(GameState* d_state, ArenaMesh* d_arena, int frameskip);
    void copyTransitionBallPredToCurrent();
    void packBallPredForDones(GameState* d_state, ArenaMesh* d_arena, int frameskip);
    void setBallPredHorizons(const BallPredHorizons& horizons);
    BallPredHorizons getBallPredHorizons(int frameskip) const;
    void invalidateBallPredCache(const bool* mask = nullptr);
    void setHoopsBallPredCacheEnabled(bool enabled);
    bool getHoopsBallPredCacheEnabled() const { return hoopsBallPredCacheEnabled; }
    void getHoopsBallPredCacheStats(uint64_t& checks, uint64_t& hits) const;
    void resetHoopsBallPredCacheStats();

    // Pack canonical state before and after same-step autoreset
    void packState(GameState* d_state, const bool* resetMask = nullptr);
    void packTransitionState(GameState* d_state, int touchWindow);

    // Pack rewards and dones
    void packRewardsDones(GameState* d_state, int touchWindow = 1);
    void packRawMatchState(GameState* d_state, const bool* resetMask = nullptr);

    // DLPack accessors (caller owns the capsule)
    DLManagedTensor* getObsTensor();
    DLManagedTensor* getTransitionObsTensor();
    DLManagedTensor* getBallPredTensor();
    DLManagedTensor* getTransitionBallPredTensor();
    DLManagedTensor* getStateTensor();
    DLManagedTensor* getTransitionStateTensor();
    DLManagedTensor* getActionsTensor();
    DLManagedTensor* getRewardsTensor();
    DLManagedTensor* getDonesTensor();
    DLManagedTensor* getScoreDifferenceTensor();
    DLManagedTensor* getEpisodeTicksTensor();
    DLManagedTensor* getTransitionScoreDifferenceTensor();
    DLManagedTensor* getTransitionEpisodeTicksTensor();
    DLManagedTensor* getOvertimeTensor();
    DLManagedTensor* getTransitionOvertimeTensor();
    DLManagedTensor* getTransitionCarTouchesTensor();

    const bool* getDones() const { return d_dones; }

    // Copy external actions into internal buffer
    void setActions(const int32_t* src);
    void setContinuousActions(const float* src);
    void setContinuousSubstepActions(const float* src, int nSegs);

    const DiscreteControls* getActions() const { return d_actions; }
    const ContinuousControls* getContinuousActions() const
    {
        return d_continuousActions;
    }
    const ContinuousControls* getContinuousSubstepActions(int seg) const
    {
        return d_substepActions + static_cast<size_t>(seg) * nSim * nCars;
    }

    // Set state from contiguous device buffers
    void setBall(
        GameState* d_state,
        const float* pos,
        const float* vel,
        const float* ang,
        const int64_t* simulationIndices = nullptr,
        int nSelected = -1,
        const bool* resetMask = nullptr,
        bool primeContacts = true,
        const int64_t* sourceIndices = nullptr,
        int bankSize = -1);

    void primeRestoredContacts(GameState* d_state,
        const int64_t* simulationIndices, int nSelected, const bool* resetMask);

    void setCar(
        GameState* d_state,
        Workspace* d_space,
        ArenaMesh* d_arena,
        const float* pos,
        const float* rot,
        const float* vel,
        const float* ang,
        const void* demoed,
        bool byteDemoed,
        const float* boost = nullptr,
        const float* internalState = nullptr,
        const int64_t* simulationIndices = nullptr,
        int nSelected = -1,
        const bool* resetMask = nullptr,
        const int64_t* sourceIndices = nullptr,
        int bankSize = -1);
    void setMatchState(GameState* d_state, const int32_t* blueScore,
        const int32_t* orangeScore, const int32_t* episodeTicks,
        const int64_t* simulationIndices = nullptr, int nSelected = -1,
        const bool* resetMask = nullptr,
        const int64_t* sourceIndices = nullptr, int bankSize = -1);
    void resetBoostPads(GameState* d_state,
        const int64_t* simulationIndices = nullptr, int nSelected = -1,
        const bool* resetMask = nullptr);

    // Properties
    int getObsDim() const { return obsDim; }
    int getActDim() const { return actDim; }

    int getMaxTicks() const { return maxTicks; }
    void setMaxTicks(int ticks) { maxTicks = ticks; }
    int getOvertimeTimeoutTicks() const { return overtimeTimeoutTicks; }
    void setOvertimeTimeoutTicks(int ticks) { overtimeTimeoutTicks = ticks; }
    int getNoTouchTimeoutTicks() const { return noTouchTimeoutTicks; }
    void setNoTouchTimeoutTicks(int ticks) { noTouchTimeoutTicks = ticks; }
};
