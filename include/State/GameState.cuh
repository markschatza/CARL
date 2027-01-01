#pragma once

#include "../RLConstants.cuh"
#include "../Cuda/Math.cuh"
#include "../Cuda/Common.cuh"
#include "../Cuda/DeviceArray.cuh"
#include "Controls.cuh"

struct GoalState
{
    int blueScore;
    int orangeScore;
    int lastScorer;
    int tick;
    bool overtime;
};

struct BallState
{
    const int nBall;

    DeviceArray<Vec3> pos;
    DeviceArray<Vec3> vel;
    DeviceArray<Vec3> ang;
    DeviceArray<Vec3> imp;

    DeviceArray<Vec3> integrationPos;
    DeviceArray<Vec3> integrationVel;
    DeviceArray<Vec3> exportedPos;
    DeviceArray<Vec3> exportedVel;
    DeviceArray<int>  integrationValid;
    DeviceArray<int>  hoopsLaunchTicks;

    BallState(const int nBall)
        : nBall(nBall), pos(nBall), vel(nBall)
        , ang(nBall), imp(nBall), integrationPos(nBall)
        , integrationVel(nBall), exportedPos(nBall)
        , exportedVel(nBall), integrationValid(nBall)
        , hoopsLaunchTicks(nBall)
    {}

    void reset()
    {
        imp.fill(0);
        integrationValid.fill(0);
        hoopsLaunchTicks.fill(0);
    }
};

struct CarInternalState
{
    // Ground
    int   isOnGround;
    float airTime;
    float airTimeSinceJump;
    float handbrakeVal;

    // Jump
    int   hasJumped;
    int   isJumping;
    float jumpTime;
    int   lastJump;

    // Flip
    int   hasDoubleJumped;
    int   hasFlipped;
    int   isFlipping;
    float flipTime;

    // Auto-flip
    int   isAutoFlipping;
    float autoFlipTimer;
    float autoFlipTorqueScale;
    Vec3  flipRelTorque;

    // Demo respawn selection
    int respawnIdx;
    int lastRespawnDir;

    // Boost
    int   isBoosting;
    float boost;
    float boostingTime;
    float timeSinceBoosted;
};

enum CarInternalField
{
    CAR_INT_ON_GROUND,
    CAR_INT_AIR_TIME_SINCE_JUMP,
    CAR_INT_HANDBRAKE,
    CAR_INT_HAS_JUMPED,
    CAR_INT_IS_JUMPING,
    CAR_INT_LAST_JUMP,
    CAR_INT_JUMP_TIME,
    CAR_INT_HAS_DOUBLE_JUMPED,
    CAR_INT_HAS_FLIPPED,
    CAR_INT_IS_FLIPPING,
    CAR_INT_FLIP_TIME,
    CAR_INT_IS_AUTO_FLIPPING,
    CAR_INT_AUTO_FLIP_TIMER,
    CAR_INT_AUTO_FLIP_TORQUE_SCALE,
    CAR_INT_FLIP_TORQUE_X,
    CAR_INT_FLIP_TORQUE_Y,
    CAR_INT_FLIP_TORQUE_Z,
    CAR_INT_IS_BOOSTING,
    CAR_INT_BOOSTING_TIME,
    CAR_INTERNAL_SIZE
};

struct CarState
{
    DeviceArray<Vec3>  pos;
    DeviceArray<Vec3>  vel;
    DeviceArray<Vec3>  ang;
    DeviceArray<Vec3>  cen;
    DeviceArray<Vec3>  imp;
    DeviceArray<Quat>  rot;
    DeviceArray<int>   isDemoed;
    DeviceArray<float> demoRespawnTimer;
    DeviceArray<int>   carContactIdx;       // Index of car last bumped
    DeviceArray<float> carContactCooldown;  // Ticks since last bump
    DeviceArray<int>   ballHitTick;         // Last extra impulse tick
    DeviceArray<int>   ballContactTick;     // Last live contact tick
    DeviceArray<int>   wheelSource;         // Source of last wheel hit
    DeviceArray<int>   wheelContact;        // Last controller suspension contact
    DeviceArray<int>   arenaContactTick;    // Last arena contact tick
    DeviceArray<uint8_t> hitbox;            // HitboxType per car (0=Octane, 1=Dominus)

    DeviceArray<CarControls>      controls;
    DeviceArray<CarInternalState> internal;

    CarState(int nTotalCars)
        : pos(nTotalCars)
        , vel(nTotalCars)
        , ang(nTotalCars)
        , cen(nTotalCars)
        , imp(nTotalCars)
        , rot(nTotalCars)
        , isDemoed(nTotalCars)
        , demoRespawnTimer(nTotalCars)
        , carContactIdx(nTotalCars)
        , carContactCooldown(nTotalCars)
        , ballHitTick(nTotalCars)
        , ballContactTick(nTotalCars)
        , wheelSource(nTotalCars * NUM_WHEELS)
        , wheelContact(nTotalCars * NUM_WHEELS)
        , arenaContactTick(nTotalCars)
        , hitbox(nTotalCars)
        , controls(nTotalCars)
        , internal(nTotalCars)
    {
        controls.fill(0);
        hitbox.fill(HITBOX_OCTANE);
    }

    CARL_HD CARL_FI Vec3 getHitboxCenter(int i)
    {
        return pos[i] + rot[i].toWorld(carHitboxParams(hitbox[i]).offsets);
    }

    void reset()
    {
        imp.fill(0);

        isDemoed.fill(0);
        demoRespawnTimer.fill(0);
        carContactIdx.fill(0xFF);
        carContactCooldown.fill(0);
        ballHitTick.fill(0xFF);
        ballContactTick.fill(0xFF);
        wheelSource.fill(WHEEL_SOURCE_NONE);
        wheelContact.fill(0);
        arenaContactTick.fill(0xFF);

        std::vector<CarInternalState> hInternal(internal.count);
        for (int i = 0; i < internal.count; i++)
        {
            hInternal[i].isOnGround = true;
            hInternal[i].boost = BOOST_SPAWN_AMOUNT;
        }

        CUDA_CHECK(cudaMemcpy(internal, hInternal.data(),
            internal.count * sizeof(CarInternalState), CARL_HToD));
    }
};

struct ReplayOrigin
{
    int tickOffset, seed, lanePlusOne;
};

struct GameState
{
    const int nSim;
    const int nBlue;
    const int nOrange;
    const int nCars;
    const int nTotalCars;
    const int seed;
    const GameMode gameMode;
    const int nBoostPads;

    int tickCount;
    DeviceArray<ReplayOrigin> replayOrigin;

    CARL_HD CARL_FI bool isHoops() const { return gameMode == GAME_MODE_HOOPS; }
    CARL_HD CARL_FI float ballRadius() const { return modeBallRadius(gameMode); }
    CARL_HD CARL_FI float ballInvInertia() const { return modeBallInvInertia(gameMode); }
    CARL_HD CARL_FI float ballArenaContactBreak() const { return modeBallArenaContactBreak(gameMode); }
    CARL_HD CARL_FI float carBallContactBreak() const { return modeCarBallContactBreak(gameMode); }
    CARL_HD CARL_FI Vec3 obsPositionScale() const { return modeObsPositionScale(gameMode); }
    CARL_HD CARL_FI CarHitboxParams carHitbox(int carIdx) const
    {
        return carHitboxParams(cars.hitbox[carIdx]);
    }

    CARL_D CARL_FI int laneTick(int lane) const
    {
        return tickCount + replayOrigin[lane].tickOffset;
    }

    CARL_D CARL_FI uint32_t demoSeed(int car) const
    {
        const int lane = car / nCars;
        const auto origin = replayOrigin[lane];
        const int sourceCar = origin.lanePlusOne
            ? (origin.lanePlusOne - 1) * nCars + car % nCars : car;
        return (uint32_t)(origin.lanePlusOne ? origin.seed : seed)
            ^ (uint32_t)sourceCar * 0x9e3779b9u ^ (uint32_t)laneTick(lane);
    }
    DeviceArray<int> episodeTicks;
    DeviceArray<int> lastBallTouchTicks;

    BallState ball;
    CarState  cars;

    DeviceArray<float> boostPadCooldowns;
    DeviceArray<GoalState> goals;

    DeviceArray<int> ballArenaContactTick;

    GameState(const int nSim, const int nBlue,
              const int nOrange, const int seed,
              const GameMode gameMode = GAME_MODE_SOCCAR,
              const HitboxType blueHitbox = HITBOX_OCTANE,
              const HitboxType orangeHitbox = HITBOX_OCTANE)
        : nSim(nSim)
        , nBlue(nBlue)
        , nOrange(nOrange)
        , nCars(nBlue + nOrange)
        , nTotalCars(nSim * nCars)
        , seed(seed)
        , gameMode(gameMode)
        , nBoostPads(modeNumBoostPads(gameMode))
        , tickCount(0)
        , replayOrigin(nSim)
        , episodeTicks(nSim)
        , lastBallTouchTicks(nSim)
        , ball(nSim)
        , cars(nTotalCars)
        , boostPadCooldowns(nSim * nBoostPads)
        , goals(nSim)
        , ballArenaContactTick(nSim)
    {
        if (blueHitbox != HITBOX_OCTANE || orangeHitbox != HITBOX_OCTANE)
        {
            std::vector<uint8_t> hHitbox(nTotalCars);
            for (int sim = 0; sim < nSim; sim++)
            {
                const int base = sim * nCars;
                for (int c = 0; c < nCars; c++)
                {
                    hHitbox[base + c] = static_cast<uint8_t>(c < nBlue ? blueHitbox : orangeHitbox);
                }
            }
            CUDA_CHECK(cudaMemcpy(cars.hitbox, hHitbox.data(),
                nTotalCars * sizeof(uint8_t), CARL_HToD));
        }
    }

    void reset()
    {
        tickCount = 0;
        replayOrigin.fill(0);
        episodeTicks.fill(0);
        lastBallTouchTicks.fill(0);
        ball.reset();
        cars.reset();
        boostPadCooldowns.fill(0);
        goals.fill(0);
        ballArenaContactTick.fill(0xFF);
    }
};
