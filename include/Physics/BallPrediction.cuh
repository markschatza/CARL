#pragma once

#include <cstdint>

#include "EnvIO.cuh"
#include "Physics/BallArena/Contact.cuh"
#include "Physics/BallArena/Solver.cuh"
#include "Physics/Goals.cuh"
#include "Physics/Observations.cuh"
#include "RLConstants.cuh"
#include "State/GameState.cuh"

constexpr float BP_SIDE_X = 4096.f;
constexpr float BP_BACK_Y = 5120.f;
constexpr float BP_CEIL_Z = 2048.f;
constexpr float BP_CORNER_SUM = 8064.f;
constexpr float BP_R_FLOOR_SIDE = 256.f;
constexpr float BP_R_FLOOR_CORNER = 256.f;
constexpr float BP_R_FLOOR_BACK = 160.f;
constexpr float BP_R_FLOOR_BACK_GOAL = 96.f;
constexpr float BP_R_CEIL = 512.f;

// Vertical corner-to-45-degree fillets fitted to assets/arena.obj (rms <= 0.23 UU)
constexpr float BP_VCORNER_BACK_CX = 2587.645f;
constexpr float BP_VCORNER_BACK_CY = 4253.265f;
constexpr float BP_VCORNER_BACK_R = 864.996f;
constexpr float BP_VCORNER_SIDE_CX = 3233.469f;
constexpr float BP_VCORNER_SIDE_CY = 3613.837f;
constexpr float BP_VCORNER_SIDE_R = 860.404f;

CARL_D CARL_FI void bpPushContact(
    BallArenaContact* contacts,
    int& count,
    const Vec3& center,
    const Vec3& normal,
    float depth)
{
    if (depth > -BALL_ARENA_CONTACT_BREAK && count < 8)
    {
        contacts[count++] = {
            center - normal * (BALL_COLLISION_RADIUS - depth),
            normal * -BALL_COLLISION_RADIUS,
            normal,
            depth
        };
    }
}

CARL_D CARL_FI bool soccarBallNearGoalMouth(const Vec3& center)
{
    return fabsf(center.x) <= 1050.f && fabsf(center.y) >= 4990.f && center.z <= 760.f;
}

// Compute inward 2D distance and normal to the rounded vertical arena perimeter in (ax, ay),
// including the curved transitions between the side/back walls and the 45-degree corner wall.
CARL_D CARL_FI void bpPerimeterWallProfile(
    float ax,
    float ay,
    float sx,
    float sy,
    float& outDist,
    Vec3& outNormal)
{
    const float distSide = BP_SIDE_X - ax;
    const float distBack = BP_BACK_Y - ay;
    const float distCorner = (BP_CORNER_SUM - (ax + ay)) * SQRT_1_2;

    float wallDist = distSide;
    Vec3 wn = { -sx, 0.f, 0.f };
    if (distBack < wallDist)
    {
        wallDist = distBack;
        wn = { 0.f, -sy, 0.f };
    }
    if (distCorner < wallDist)
    {
        wallDist = distCorner;
        wn = { -sx * SQRT_1_2, -sy * SQRT_1_2, 0.f };
    }

    // Back-wall to 45-degree corner vertical fillet
    const float bdx = ax - BP_VCORNER_BACK_CX;
    const float bdy = ay - BP_VCORNER_BACK_CY;
    if (bdx > 0.f && bdy > 0.f && bdx < bdy)
    {
        const float r = sqrtf(bdx * bdx + bdy * bdy);
        if (r > 1e-4f)
        {
            const float d = BP_VCORNER_BACK_R - r;
            if (d < wallDist)
            {
                const float inv = 1.f / r;
                wallDist = d;
                wn = { -sx * bdx * inv, -sy * bdy * inv, 0.f };
            }
        }
    }

    // Side-wall to 45-degree corner vertical fillet
    const float sdx = ax - BP_VCORNER_SIDE_CX;
    const float sdy = ay - BP_VCORNER_SIDE_CY;
    if (sdx > 0.f && sdy > 0.f && sdy < sdx)
    {
        const float r = sqrtf(sdx * sdx + sdy * sdy);
        if (r > 1e-4f)
        {
            const float d = BP_VCORNER_SIDE_R - r;
            if (d < wallDist)
            {
                const float inv = 1.f / r;
                wallDist = d;
                wn = { -sx * sdx * inv, -sy * sdy * inv, 0.f };
            }
        }
    }

    outDist = wallDist;
    outNormal = wn;
}

// Register-only analytic Soccar SDF matching floor/walls/ceiling, 45-degree corners,
// vertical corner-to-wall fillets, back/side/corner floor fillets (R=160/256 with [960,1344]
// smoothstep to R=96), and ceiling fillets (z=2048, R=512).
CARL_D CARL_FI int gatherAnalyticSoccarContacts(
    BallArenaContact* contacts,
    const Vec3& center)
{
    int count = 0;
    const float ax = fabsf(center.x);
    const float ay = fabsf(center.y);
    const float sx = center.x >= 0.f ? 1.f : -1.f;
    const float sy = center.y >= 0.f ? 1.f : -1.f;

    float wallDist = 0.f;
    Vec3 wn = Vec3::zero();
    bpPerimeterWallProfile(ax, ay, sx, sy, wallDist, wn);

    // Select floor fillet radius matching arena.obj:
    // side & 45-degree corner = 256, back wall = 160 (tapering to 96 over |x| in [960, 1344]).
    float rFloor = BP_R_FLOOR_SIDE;
    if (fabsf(wn.y) > 0.99f)
    {
        const float t = clampf((ax - 960.f) / 384.f, 0.f, 1.f);
        rFloor = BP_R_FLOOR_BACK_GOAL + (BP_R_FLOOR_BACK - BP_R_FLOOR_BACK_GOAL) * (t * t * (3.f - 2.f * t));
    }
    else if (fabsf(wn.x) > 0.1f && fabsf(wn.y) > 0.1f)
    {
        // Blend smoothly between back (160) and 45-deg corner (256) around the vertical fillet
        const float tBack = clampf((fabsf(wn.y) - SQRT_1_2) / (1.f - SQRT_1_2), 0.f, 1.f);
        rFloor = BP_R_FLOOR_CORNER + (BP_R_FLOOR_BACK - BP_R_FLOOR_CORNER) * (tBack * tBack * (3.f - 2.f * tBack));
    }

    if (center.z < rFloor && wallDist < rFloor)
    {
        const float u = rFloor - wallDist;
        const float v = rFloor - center.z;
        const float r = sqrtf(u * u + v * v);
        if (r > 1e-4f)
        {
            const Vec3 normal = (wn * u + WORLD_Z * v) * (1.f / r);
            bpPushContact(contacts, count, center, normal, BALL_COLLISION_RADIUS - (rFloor - r));
        }
    }
    else if (center.z > (BP_CEIL_Z - BP_R_CEIL) && wallDist < BP_R_CEIL)
    {
        const float u = BP_R_CEIL - wallDist;
        const float v = center.z - (BP_CEIL_Z - BP_R_CEIL);
        const float r = sqrtf(u * u + v * v);
        if (r > 1e-4f)
        {
            const Vec3 normal = (wn * u - WORLD_Z * v) * (1.f / r);
            bpPushContact(contacts, count, center, normal, BALL_COLLISION_RADIUS - (BP_R_CEIL - r));
        }
    }
    else
    {
        bpPushContact(contacts, count, center, WORLD_Z, BALL_COLLISION_RADIUS - center.z);
        bpPushContact(contacts, count, center, { 0.f, 0.f, -1.f }, BALL_COLLISION_RADIUS - (BP_CEIL_Z - center.z));
        bpPushContact(contacts, count, center, wn, BALL_COLLISION_RADIUS - wallDist);
    }

    return count;
}

CARL_D CARL_FI void ballOnlyTick(
    Vec3& posBT,
    Vec3& velBT,
    Vec3& ang,
    ArenaMesh* __restrict__ arena = nullptr)
{
    if (velBT.lenSq() == 0.f && ang.lenSq() == 0.f)
    {
        return;
    }

    const Vec3 pos = posBT * 50.f;
    const float goalThreshold = SOCCAR_GOAL_SCORE_BASE_THRESHOLD_Y + BALL_RADIUS;
    if (fabsf(pos.y) > goalThreshold)
    {
        velBT = Vec3::zero();
        ang = Vec3::zero();
        return;
    }

    const Vec3 dampedBT = velBT * powf(1.f - BALL_DRAG, PHYS_DT);
    const Vec3 preSolveBT = dampedBT + (WORLD_GRAVITY * .02f) * PHYS_DT;

    const bool interior = fabsf(pos.x) < 3500.f
        && fabsf(pos.y) < 4500.f
        && (fabsf(pos.x) + fabsf(pos.y)) < 7300.f
        && pos.z > 105.f
        && pos.z < 1850.f;

    if (interior)
    {
        velBT = preSolveBT;
        posBT = posBT + velBT * PHYS_DT;
    }
    else
    {
        BallArenaContact contacts[8];
        const int count = (arena && soccarBallNearGoalMouth(pos))
            ? gatherDefaultBallArenaContacts(contacts, pos, arena)
            : gatherAnalyticSoccarContacts(contacts, pos);
        if (count == 0)
        {
            velBT = preSolveBT;
            posBT = posBT + velBT * PHYS_DT;
        }
        else
        {
            const Vec3 velNoExt = dampedBT * 50.f;
            const Vec3 preSolveVel = preSolveBT * 50.f;

            BallArenaSolverBody body = {
                pos,
                preSolveVel,
                velNoExt,
                ang,
                Vec3::zero(),
                Vec3::zero(),
                Vec3::zero(),
                Vec3::zero()
            };

            solveBallArenaContacts<8>(body, contacts, count, false);

            velBT = (body.vel - preSolveVel).lenSq() == 0.f ? preSolveBT : body.vel * .02f;
            posBT = posBT + (body.pushVel * .02f) * PHYS_DT + velBT * PHYS_DT;
            ang = body.ang;
        }
    }

    const float maxVelBT = BALL_MAX_SPEED * .02f;
    const float velSq = velBT.lenSq();
    if (velSq > maxVelBT * maxVelBT)
    {
        velBT = velBT * (maxVelBT * rsqrtf(velSq));
    }

    const float angSq = ang.lenSq();
    if (angSq > BALL_MAX_ANG_SPEED * BALL_MAX_ANG_SPEED)
    {
        ang = ang * (BALL_MAX_ANG_SPEED * rsqrtf(angSq));
    }
}

constexpr int MAX_HOOPS_PRED_CONTACTS = 22;

CARL_D CARL_NI void ballOnlyTickHoopsMesh(
    const Vec3& pos,
    const Vec3& dampedBT,
    const Vec3& preSolveBT,
    Vec3& posBT,
    Vec3& velBT,
    Vec3& ang,
    ArenaMesh* __restrict__ arena)
{
    BallArenaContact contacts[MAX_HOOPS_PRED_CONTACTS];
    const int count = gatherBallArenaContacts(contacts, pos, arena, MAX_HOOPS_PRED_CONTACTS);
    if (count == 0)
    {
        velBT = preSolveBT;
        posBT = posBT + velBT * PHYS_DT;
    }
    else
    {
        const Vec3 velNoExt = dampedBT * 50.f;
        const Vec3 preSolveVel = preSolveBT * 50.f;
        BallArenaSolverBody body = {
            pos, preSolveVel, velNoExt, ang,
            Vec3::zero(), Vec3::zero(), Vec3::zero(), Vec3::zero()
        };
        solveBallArenaContacts<MAX_HOOPS_PRED_CONTACTS>(body, contacts, count, false, HOOPS_BALL_INV_INERTIA);
        velBT = (body.vel - preSolveVel).lenSq() == 0.f ? preSolveBT : body.vel * .02f;
        posBT = posBT + (body.pushVel * .02f) * PHYS_DT + velBT * PHYS_DT;
        ang = body.ang;
    }
}

CARL_D CARL_NI void ballOnlyTickHoopsFlatPlane(
    const Vec3& pos,
    const Vec3& dampedBT,
    const Vec3& preSolveBT,
    Vec3& posBT,
    Vec3& velBT,
    Vec3& ang)
{
    BallArenaContact contacts[1];
    const int count = gatherHoopsFlatPlaneContact(contacts, pos);
    if (count == 0)
    {
        velBT = preSolveBT;
        posBT = posBT + velBT * PHYS_DT;
        return;
    }
    const Vec3 velNoExt = dampedBT * 50.f;
    const Vec3 preSolveVel = preSolveBT * 50.f;
    BallArenaSolverBody body = {
        pos, preSolveVel, velNoExt, ang,
        Vec3::zero(), Vec3::zero(), Vec3::zero(), Vec3::zero()
    };
    solveBallArenaContacts<1>(body, contacts, count, false, HOOPS_BALL_INV_INERTIA);
    velBT = (body.vel - preSolveVel).lenSq() == 0.f ? preSolveBT : body.vel * .02f;
    posBT = posBT + (body.pushVel * .02f) * PHYS_DT + velBT * PHYS_DT;
    ang = body.ang;
}

CARL_D CARL_FI void ballOnlyTickHoops(
    Vec3& posBT,
    Vec3& velBT,
    Vec3& ang,
    int& hoopsLaunchTicks,
    ArenaMesh* __restrict__ arena,
    float dragFactor = powf(1.f - BALL_DRAG, PHYS_DT))
{
    bool sleeping = velBT.lenSq() == 0.f && ang.lenSq() == 0.f;
    const Vec3 pos = posBT * 50.f;

    if (sleeping && pos.x == 0.f && pos.y == 0.f)
    {
        if (hoopsLaunchTicks >= HOOPS_BALL_LAUNCH_TICKS)
        {
            velBT = { 0.f, 0.f, HOOPS_BALL_LAUNCH_VEL_Z * .02f };
            hoopsLaunchTicks = 0;
            sleeping = false;
        }
        else
        {
            hoopsLaunchTicks++;
            return;
        }
    }
    else
    {
        hoopsLaunchTicks = 0;
    }

    if (sleeping) return;

    if (checkHoopsGoalScorer(pos) != 0)
    {
        velBT = Vec3::zero();
        ang = Vec3::zero();
        return;
    }

    const Vec3 dampedBT = velBT * dragFactor;
    const Vec3 preSolveBT = dampedBT + (WORLD_GRAVITY * .02f) * PHYS_DT;

    const bool clearOfWalls = fabsf(pos.x) < 2865.f && fabsf(pos.y) < 3480.f;
    if (hoopsBallInFreeFlight(pos))
    {
        velBT = preSolveBT;
        posBT = posBT + velBT * PHYS_DT;
    }
    else if (clearOfWalls && (hoopsBallInMeshFreeInterior(pos) || hoopsBallCellEmpty(pos, arena)))
    {
        if (pos.z > 105.f && pos.z < 1715.f)
        {
            velBT = preSolveBT;
            posBT = posBT + velBT * PHYS_DT;
        }
        else
        {
            ballOnlyTickHoopsFlatPlane(pos, dampedBT, preSolveBT, posBT, velBT, ang);
        }
    }
    else
    {
        ballOnlyTickHoopsMesh(pos, dampedBT, preSolveBT, posBT, velBT, ang, arena);
    }

    const float maxVelBT = BALL_MAX_SPEED * .02f;
    const float velSq = velBT.lenSq();
    if (velSq > maxVelBT * maxVelBT)
    {
        velBT = velBT * (maxVelBT * rsqrtf(velSq));
    }

    const float angSq = ang.lenSq();
    if (angSq > BALL_MAX_ANG_SPEED * BALL_MAX_ANG_SPEED)
    {
        ang = ang * (BALL_MAX_ANG_SPEED * rsqrtf(angSq));
    }
}

__global__ void ballPredDirectKernel(
    GameState* __restrict__ state,
    ArenaMesh* __restrict__ arena,
    Vec3* __restrict__ predPosBT,
    Vec3* __restrict__ predVelBT,
    BallPredHorizons horizons,
    const bool* __restrict__ activeMask)
{
    const int simIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (simIdx >= state->nSim) return;
    if (activeMask && !activeMask[simIdx]) return;

    const Vec3 pos = Vec3::ldg(state->ball.pos[simIdx]);
    const Vec3 vel = Vec3::ldg(state->ball.vel[simIdx]);
    const Vec3 ang = Vec3::ldg(state->ball.ang[simIdx]);

    const bool intValid = state->ball.integrationValid[simIdx] != 0;
    Vec3 pBT = intValid && (pos - state->ball.exportedPos[simIdx]).lenSq() == 0.f
        ? state->ball.integrationPos[simIdx]
        : pos * .02f;
    Vec3 vBT = intValid && (vel - state->ball.exportedVel[simIdx]).lenSq() == 0.f
        ? state->ball.integrationVel[simIdx]
        : vel * .02f;
    Vec3 a = ang;

    const int maxTick = horizons.ticks[BALL_PRED_COUNT - 1];
    const int base = simIdx * BALL_PRED_COUNT;
    int nextOut = 0;

    for (int tick = 1; tick <= maxTick; tick++)
    {
        ballOnlyTick(pBT, vBT, a, arena);

        while (nextOut < BALL_PRED_COUNT && tick == horizons.ticks[nextOut])
        {
            predPosBT[base + nextOut] = pBT;
            predVelBT[base + nextOut] = vBT;
            nextOut++;
        }
    }
}

constexpr int HOOPS_BP_CACHE_EXTRA_TICKS = 128;
constexpr int HOOPS_BP_CACHE_BLOCK = 64;
constexpr float HOOPS_BP_CACHE_POS_TOL_SQ = 1e-8f; // (1e-4 BT = 0.005 UU)^2
constexpr float HOOPS_BP_CACHE_VEL_TOL_SQ = 1e-6f; // (1e-3 BT/s = 0.05 uu/s)^2
constexpr float HOOPS_BP_CACHE_ANG_TOL_SQ = 1e-6f; // (1e-3 rad/s)^2

CARL_D CARL_FI void loadBallPredictionState(
    const GameState* __restrict__ state,
    int simIdx,
    Vec3& pBT,
    Vec3& vBT,
    Vec3& a,
    int& hoopsLaunchTicks)
{
    const Vec3 pos = Vec3::ldg(state->ball.pos[simIdx]);
    const Vec3 vel = Vec3::ldg(state->ball.vel[simIdx]);
    const Vec3 ang = Vec3::ldg(state->ball.ang[simIdx]);

    const bool intValid = state->ball.integrationValid[simIdx] != 0;
    pBT = intValid && (pos - state->ball.exportedPos[simIdx]).lenSq() == 0.f
        ? state->ball.integrationPos[simIdx]
        : pos * .02f;
    vBT = intValid && (vel - state->ball.exportedVel[simIdx]).lenSq() == 0.f
        ? state->ball.integrationVel[simIdx]
        : vel * .02f;
    a = ang;
    hoopsLaunchTicks = state->ball.hoopsLaunchTicks[simIdx];
}

CARL_D CARL_FI uint8_t clampLaunchTicksByte(int launchTicks)
{
    if (launchTicks <= 0) return 0;
    if (launchTicks >= 255) return 255;
    return static_cast<uint8_t>(launchTicks);
}

__global__ void ballPredHoopsKernel(
    GameState* __restrict__ state,
    ArenaMesh* __restrict__ arena,
    Vec3* __restrict__ predPosBT,
    Vec3* __restrict__ predVelBT,
    BallPredHorizons horizons,
    const bool* __restrict__ activeMask)
{
    const int simIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (simIdx >= state->nSim) return;
    if (activeMask && !activeMask[simIdx]) return;

    Vec3 pBT, vBT, a;
    int hoopsLaunchTicks = 0;
    loadBallPredictionState(state, simIdx, pBT, vBT, a, hoopsLaunchTicks);

    const int maxTick = horizons.ticks[BALL_PRED_COUNT - 1];
    const int base = simIdx * BALL_PRED_COUNT;
    int nextOut = 0;

    for (int tick = 1; tick <= maxTick; tick++)
    {
        ballOnlyTickHoops(pBT, vBT, a, hoopsLaunchTicks, arena);

        while (nextOut < BALL_PRED_COUNT && tick == horizons.ticks[nextOut])
        {
            predPosBT[base + nextOut] = pBT;
            predVelBT[base + nextOut] = vBT;
            nextOut++;
        }
    }
}

__global__ void hoopsBallPredInvalidateKernel(
    uint8_t* __restrict__ cacheValid,
    int nSim,
    const bool* __restrict__ mask)
{
    const int simIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (simIdx >= nSim) return;
    if (!mask || mask[simIdx])
    {
        cacheValid[simIdx] = 0;
    }
}

__global__ void hoopsBallPredCheckCacheKernel(
    const GameState* __restrict__ state,
    const Vec3* __restrict__ cachePosBT,
    const Vec3* __restrict__ cacheVelBT,
    const Vec3* __restrict__ cacheAng,
    const uint8_t* __restrict__ cacheLaunch,
    int* __restrict__ cacheOffset,
    const uint8_t* __restrict__ cacheValid,
    int* __restrict__ dirtyIndices,
    int* __restrict__ dirtyCount,
    unsigned long long* __restrict__ cacheStats,
    int nSim,
    int maxOffsetSlot,
    int advanceSlots,
    const bool* __restrict__ activeMask)
{
    __shared__ int s_dirtyCount;
    __shared__ int s_checkCount;
    __shared__ int s_hitCount;
    __shared__ int s_baseOffset;
    __shared__ int s_localIdx[HOOPS_BP_CACHE_BLOCK];

    if (threadIdx.x == 0)
    {
        s_dirtyCount = 0;
        s_checkCount = 0;
        s_hitCount = 0;
    }
    __syncthreads();

    const int simIdx = blockIdx.x * blockDim.x + threadIdx.x;
    const bool active = simIdx < nSim && (!activeMask || activeMask[simIdx]);

    bool isHit = false;

    if (active)
    {
        if (cacheValid[simIdx] != 0)
        {
            const int nextOffset = cacheOffset[simIdx] + advanceSlots;
            if (nextOffset >= 0 && nextOffset <= maxOffsetSlot)
            {
                Vec3 pBT, vBT, a;
                int launchTicks = 0;
                loadBallPredictionState(state, simIdx, pBT, vBT, a, launchTicks);

                const size_t slot = static_cast<size_t>(nextOffset) * static_cast<size_t>(nSim) + simIdx;
                const Vec3 cPos = cachePosBT[slot];
                const Vec3 cVel = cacheVelBT[slot];
                const Vec3 cAng = cacheAng[slot];
                const uint8_t cLaunch = cacheLaunch[slot];

                if ((pBT - cPos).lenSq() <= HOOPS_BP_CACHE_POS_TOL_SQ
                    && (vBT - cVel).lenSq() <= HOOPS_BP_CACHE_VEL_TOL_SQ
                    && (a - cAng).lenSq() <= HOOPS_BP_CACHE_ANG_TOL_SQ
                    && clampLaunchTicksByte(launchTicks) == cLaunch)
                {
                    cacheOffset[simIdx] = nextOffset;
                    isHit = true;
                }
            }
        }
    }

    if (active)
    {
        atomicAdd(&s_checkCount, 1);
        if (isHit)
        {
            atomicAdd(&s_hitCount, 1);
        }
        else
        {
            const int localSlot = atomicAdd(&s_dirtyCount, 1);
            s_localIdx[localSlot] = simIdx;
        }
    }
    __syncthreads();

    if (threadIdx.x == 0)
    {
        if (s_dirtyCount > 0)
        {
            s_baseOffset = atomicAdd(dirtyCount, s_dirtyCount);
        }
        if (cacheStats && s_checkCount > 0)
        {
            atomicAdd(&cacheStats[0], static_cast<unsigned long long>(s_checkCount));
            if (s_hitCount > 0)
            {
                atomicAdd(&cacheStats[1], static_cast<unsigned long long>(s_hitCount));
            }
        }
    }
    __syncthreads();

    if (threadIdx.x < s_dirtyCount)
    {
        dirtyIndices[s_baseOffset + threadIdx.x] = s_localIdx[threadIdx.x];
    }
}

constexpr int HOOPS_BP_REFILL_BLOCK = 32;
static_assert(HOOPS_BP_REFILL_BLOCK == 32, "32-bit hit mask requires a 32-thread block");

__global__ void hoopsBallPredRefillCacheKernel(
    const GameState* __restrict__ state,
    ArenaMesh* __restrict__ arena,
    Vec3* __restrict__ cachePosBT,
    Vec3* __restrict__ cacheVelBT,
    Vec3* __restrict__ cacheAng,
    uint8_t* __restrict__ cacheLaunch,
    int* __restrict__ cacheOffset,
    uint8_t* __restrict__ cacheValid,
    const int* __restrict__ dirtyIndices,
    const int* __restrict__ dirtyCount,
    int nSim,
    int cacheSlots,
    int maxOffsetSlot,
    int cacheStride)
{
    const int dirtyIdx = blockIdx.x;
    if (dirtyIdx >= *dirtyCount) return;

    const int tid = threadIdx.x;
    __shared__ BallArenaContact s_contacts[MAX_HOOPS_PRED_CONTACTS];
    __shared__ BallArenaSolverRow s_splitRows[MAX_HOOPS_PRED_CONTACTS];
    __shared__ BallArenaContact s_laneHit[HOOPS_BP_REFILL_BLOCK];
    __shared__ int s_laneTri[HOOPS_BP_REFILL_BLOCK];
    __shared__ int s_laneMesh[HOOPS_BP_REFILL_BLOCK];
    __shared__ uint32_t s_hitMask;
    __shared__ Vec3 s_meshPos;
    __shared__ int s_start;
    __shared__ int s_stop;
    __shared__ int s_needMesh;

    const size_t stride = static_cast<size_t>(nSim);
    const float dragFactor = powf(1.f - BALL_DRAG, PHYS_DT);
    const float maxVelBT = BALL_MAX_SPEED * .02f;
    const float maxVelBTSq = maxVelBT * maxVelBT;
    const float maxAngSq = BALL_MAX_ANG_SPEED * BALL_MAX_ANG_SPEED;

    int simIdx = 0;
    Vec3 pBT = Vec3::zero();
    Vec3 vBT = Vec3::zero();
    Vec3 a = Vec3::zero();
    int hoopsLaunchTicks = 0;
    int slotIdx = 1;
    int subTick = 0;
    bool meshPending = false;
    int count = 0;
    int mesh = -1;
    int base = 0;
    int localCount = 0;
    Vec3 dampedBT = Vec3::zero();
    Vec3 preSolveBT = Vec3::zero();
    Vec3 pendingPos = Vec3::zero();

    auto writeCacheSlot = [&]()
    {
        const size_t slot = static_cast<size_t>(slotIdx) * stride + simIdx;
        cachePosBT[slot] = pBT;
        cacheVelBT[slot] = vBT;
        if (slotIdx <= maxOffsetSlot)
        {
            cacheAng[slot] = a;
            cacheLaunch[slot] = clampLaunchTicksByte(hoopsLaunchTicks);
        }
        slotIdx++;
    };

    if (tid == 0)
    {
        simIdx = dirtyIndices[dirtyIdx];
        loadBallPredictionState(state, simIdx, pBT, vBT, a, hoopsLaunchTicks);
        cachePosBT[simIdx] = pBT;
        cacheVelBT[simIdx] = vBT;
        cacheAng[simIdx] = a;
        cacheLaunch[simIdx] = clampLaunchTicksByte(hoopsLaunchTicks);
    }

    auto flushSubTick = [&]()
    {
        subTick++;
        if (subTick == cacheStride)
        {
            writeCacheSlot();
            subTick = 0;
        }
    };

    auto clampState = [&]()
    {
        const float velSq = vBT.lenSq();
        if (velSq > maxVelBTSq) vBT = vBT * (maxVelBT * rsqrtf(velSq));
        const float angSq = a.lenSq();
        if (angSq > maxAngSq) a = a * (BALL_MAX_ANG_SPEED * rsqrtf(angSq));
    };

    auto solveContactsInShared = [&](const Vec3& pos, int nContacts)
    {
        if (nContacts == 0)
        {
            vBT = preSolveBT;
            pBT = pBT + vBT * PHYS_DT;
        }
        else
        {
            const Vec3 velNoExt = dampedBT * 50.f;
            const Vec3 preSolveVel = preSolveBT * 50.f;
            BallArenaSolverBody body = {
                pos, preSolveVel, velNoExt, a,
                Vec3::zero(), Vec3::zero(), Vec3::zero(), Vec3::zero()
            };
            solveBallArenaContactsWithScratch(
                body, s_contacts, nContacts, false, s_splitRows, HOOPS_BALL_INV_INERTIA);
            vBT = (body.vel - preSolveVel).lenSq() == 0.f ? preSolveBT : body.vel * .02f;
            pBT = pBT + (body.pushVel * .02f) * PHYS_DT + vBT * PHYS_DT;
            a = body.ang;
        }
    };

    while (true)
    {
        if (tid == 0)
        {
            if (meshPending)
            {
                count = finishNativeBallArenaContacts(
                    s_contacts, count, pendingPos, arena, MAX_HOOPS_PRED_CONTACTS);
                solveContactsInShared(pendingPos, count);
                clampState();
                flushSubTick();
                meshPending = false;
            }

            while (slotIdx <= cacheSlots)
            {
                if (subTick == 0 && vBT.lenSq() == 0.f && a.lenSq() == 0.f
                    && (pBT.x != 0.f || pBT.y != 0.f))
                {
                    writeCacheSlot();
                    continue;
                }

                bool sleeping = vBT.lenSq() == 0.f && a.lenSq() == 0.f;
                const Vec3 pos = pBT * 50.f;

                if (sleeping && pos.x == 0.f && pos.y == 0.f)
                {
                    if (hoopsLaunchTicks >= HOOPS_BALL_LAUNCH_TICKS)
                    {
                        vBT = { 0.f, 0.f, HOOPS_BALL_LAUNCH_VEL_Z * .02f };
                        hoopsLaunchTicks = 0;
                        sleeping = false;
                    }
                    else
                    {
                        hoopsLaunchTicks++;
                        flushSubTick();
                        continue;
                    }
                }
                else
                {
                    hoopsLaunchTicks = 0;
                }

                if (sleeping)
                {
                    flushSubTick();
                    continue;
                }

                if (checkHoopsGoalScorer(pos) != 0)
                {
                    vBT = Vec3::zero();
                    a = Vec3::zero();
                    flushSubTick();
                    continue;
                }

                dampedBT = vBT * dragFactor;
                preSolveBT = dampedBT + (WORLD_GRAVITY * .02f) * PHYS_DT;

                if (hoopsBallInFreeFlight(pos))
                {
                    vBT = preSolveBT;
                    pBT = pBT + vBT * PHYS_DT;
                    clampState();
                    flushSubTick();
                    continue;
                }

                const bool clearOfWalls = fabsf(pos.x) < 2865.f && fabsf(pos.y) < 3480.f;
                const int cellIdx = arena->ballCell3DToFlatIdx(arena->aabbToBallCell3D(pos));
                const int cellStart = __ldg(&arena->ballPrefix[cellIdx]);
                const int cellStop = __ldg(&arena->ballPrefix[cellIdx + 1]);

                if (clearOfWalls && (hoopsBallInMeshFreeInterior(pos) || cellStart == cellStop))
                {
                    if (pos.z > 105.f && pos.z < 1715.f)
                    {
                        vBT = preSolveBT;
                        pBT = pBT + vBT * PHYS_DT;
                    }
                    else
                    {
                        const int flatCount = gatherHoopsFlatPlaneContact(s_contacts, pos);
                        solveContactsInShared(pos, flatCount);
                    }
                    clampState();
                    flushSubTick();
                    continue;
                }

                if (cellStart == cellStop)
                {
                    const int planeCount = finishNativeBallArenaContacts(
                        s_contacts, 0, pos, arena, MAX_HOOPS_PRED_CONTACTS);
                    solveContactsInShared(pos, planeCount);
                    clampState();
                    flushSubTick();
                    continue;
                }

                s_meshPos = pos;
                s_start = cellStart;
                s_stop = cellStop;
                s_needMesh = 1;
                count = 0;
                mesh = -1;
                base = 0;
                localCount = 0;
                pendingPos = pos;
                meshPending = true;
                break;
            }

            if (!meshPending)
            {
                cacheOffset[simIdx] = 0;
                cacheValid[simIdx] = 1;
                s_needMesh = 0;
            }
        }
        __syncthreads();
        if (!s_needMesh) break;

        const Vec3 meshPos = s_meshPos;
        const int start = s_start;
        const int stop = s_stop;
        const int meshCap = MAX_HOOPS_PRED_CONTACTS - arena->numAnalyticPlanes;

        for (int chunkBase = start; chunkBase < stop; chunkBase += HOOPS_BP_REFILL_BLOCK)
        {
            if (tid == 0) s_hitMask = 0u;
            __syncthreads();

            const int cursor = chunkBase + tid;
            if (cursor < stop)
            {
                const int triIdx = __ldg(&arena->ballTriIdx[cursor]);
                const int current = __ldg(&arena->nativeMesh[triIdx]);
                if (current >= 0)
                {
                    BallArenaContact c;
                    if (makeBallArenaContact(c, meshPos, triIdx, arena))
                    {
                        s_laneHit[tid] = c;
                        s_laneTri[tid] = triIdx;
                        s_laneMesh[tid] = current;
                        atomicOr(&s_hitMask, 1u << tid);
                    }
                }
            }
            __syncthreads();

            if (tid == 0)
            {
                uint32_t mask = s_hitMask;
                while (mask)
                {
                    const int lane = __ffs(static_cast<int>(mask)) - 1;
                    mask &= (mask - 1u);
                    const int triIdx = s_laneTri[lane];
                    const int current = s_laneMesh[lane];

                    BallArenaContact contact = s_laneHit[lane];
                    if (current != mesh)
                    {
                        base = count;
                        localCount = 0;
                        mesh = current;
                    }

                    int slot;
                    if (localCount < 4)
                    {
                        if (count >= meshCap) continue;
                        slot = localCount++;
                        count++;
                    }
                    else
                    {
                        slot = ballContactReplacement(s_contacts + base, contact);
                    }

                    adjustBallArenaContact(contact, meshPos, triIdx, arena);
                    s_contacts[base + slot] = contact;
                }
            }
        }
    }
}

__global__ void packBallPredFromCacheKernel(
    const GameState* __restrict__ state,
    const Vec3* __restrict__ cachePosBT,
    const Vec3* __restrict__ cacheVelBT,
    const int* __restrict__ cacheOffset,
    BallPredHorizons horizons,
    int cacheStride,
    float* __restrict__ out,
    int nSim,
    int nCars,
    bool invertOrange,
    bool normalize,
    const bool* __restrict__ activeMask)
{
    const int agentIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (agentIdx >= nSim * nCars) return;

    const int simIdx = agentIdx / nCars;
    if (activeMask && !activeMask[simIdx]) return;

    const int observerIdx = agentIdx % nCars;
    const bool invert = invertOrange && (observerIdx >= state->nBlue);
    const int offset = cacheOffset[simIdx];
    const size_t stride = static_cast<size_t>(nSim);
    const Vec3 posScale = state->obsPositionScale();
    float* dst = out + static_cast<size_t>(agentIdx) * BALL_PRED_DIM;

    for (int k = 0; k < BALL_PRED_COUNT; k++)
    {
        const size_t slot = static_cast<size_t>(offset + horizons.ticks[k] / cacheStride) * stride + simIdx;
        const Vec3 p = observationVector(cachePosBT[slot] * 50.f, invert);
        const Vec3 v = observationVector(cacheVelBT[slot] * 50.f, invert);
        if (normalize)
        {
            dst[k * 6 + 0] = p.x / posScale.x;
            dst[k * 6 + 1] = p.y / posScale.y;
            dst[k * 6 + 2] = p.z / posScale.z;
            dst[k * 6 + 3] = v.x / BALL_MAX_SPEED;
            dst[k * 6 + 4] = v.y / BALL_MAX_SPEED;
            dst[k * 6 + 5] = v.z / BALL_MAX_SPEED;
        }
        else
        {
            dst[k * 6 + 0] = p.x;
            dst[k * 6 + 1] = p.y;
            dst[k * 6 + 2] = p.z;
            dst[k * 6 + 3] = v.x;
            dst[k * 6 + 4] = v.y;
            dst[k * 6 + 5] = v.z;
        }
    }
}

__global__ void packBallPredKernel(
    GameState* __restrict__ state,
    const Vec3* __restrict__ predPosBT,
    const Vec3* __restrict__ predVelBT,
    float* __restrict__ out,
    int nSim,
    int nCars,
    bool invertOrange,
    bool normalize,
    const bool* __restrict__ activeMask)
{
    const int agentIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (agentIdx >= nSim * nCars) return;

    const int simIdx = agentIdx / nCars;
    if (activeMask && !activeMask[simIdx]) return;

    const int observerIdx = agentIdx % nCars;
    const bool invert = invertOrange && (observerIdx >= state->nBlue);
    const int base = simIdx * BALL_PRED_COUNT;
    const Vec3 posScale = state->obsPositionScale();
    float* dst = out + agentIdx * BALL_PRED_DIM;

    for (int k = 0; k < BALL_PRED_COUNT; k++)
    {
        const Vec3 p = observationVector(predPosBT[base + k] * 50.f, invert);
        const Vec3 v = observationVector(predVelBT[base + k] * 50.f, invert);
        if (normalize)
        {
            dst[k * 6 + 0] = p.x / posScale.x;
            dst[k * 6 + 1] = p.y / posScale.y;
            dst[k * 6 + 2] = p.z / posScale.z;
            dst[k * 6 + 3] = v.x / BALL_MAX_SPEED;
            dst[k * 6 + 4] = v.y / BALL_MAX_SPEED;
            dst[k * 6 + 5] = v.z / BALL_MAX_SPEED;
        }
        else
        {
            dst[k * 6 + 0] = p.x;
            dst[k * 6 + 1] = p.y;
            dst[k * 6 + 2] = p.z;
            dst[k * 6 + 3] = v.x;
            dst[k * 6 + 4] = v.y;
            dst[k * 6 + 5] = v.z;
        }
    }
}
