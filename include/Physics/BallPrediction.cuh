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
constexpr float BP_CEIL_Z = 2044.f;
constexpr float BP_CORNER_SUM = 8064.f;
constexpr float BP_GOAL_CORNER_X = 800.f;
constexpr float BP_GOAL_CORNER_Z = 544.f;
constexpr float BP_GOAL_HALF_WIDTH = 896.f;
constexpr float BP_GOAL_HEIGHT = 640.f;
constexpr float BP_GOAL_BEVEL = 8.f;
constexpr float BP_GOAL_FILLET_R = 96.f;
constexpr float BP_R_FLOOR = 256.f;
constexpr float BP_R_CEIL = 512.f;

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

// Compute inward 2D distance and normal to the rounded goal-opening cross-section in (ax, z).
CARL_D CARL_FI void bpGoalMouthProfile(
    float ax,
    float z,
    float sx,
    float shrink,
    float& outDist,
    Vec3& outNormal,
    float& outEdgeX,
    float& outEdgeZ)
{
    const float gw = BP_GOAL_HALF_WIDTH + BP_GOAL_BEVEL - shrink;
    const float gh = BP_GOAL_HEIGHT + BP_GOAL_BEVEL - shrink;
    if (ax > BP_GOAL_CORNER_X && z > BP_GOAL_CORNER_Z)
    {
        const float cornerR = BP_GOAL_FILLET_R + BP_GOAL_BEVEL - shrink;
        const float ux = ax - BP_GOAL_CORNER_X;
        const float uz = z - BP_GOAL_CORNER_Z;
        const float r = sqrtf(ux * ux + uz * uz);
        if (r > 1e-4f)
        {
            const float inv = 1.f / r;
            outDist = cornerR - r;
            outNormal = { -sx * ux * inv, 0.f, -uz * inv };
            outEdgeX = sx * (BP_GOAL_CORNER_X + cornerR * ux * inv);
            outEdgeZ = BP_GOAL_CORNER_Z + cornerR * uz * inv;
            return;
        }
    }

    const float dx = gw - ax;
    const float dz = gh - z;
    if (dx < dz)
    {
        outDist = dx;
        outNormal = { -sx, 0.f, 0.f };
        outEdgeX = sx * gw;
        outEdgeZ = z;
    }
    else
    {
        outDist = dz;
        outNormal = { 0.f, 0.f, -1.f };
        outEdgeX = ax * sx;
        outEdgeZ = gh;
    }
}

// Register-only analytic Soccar SDF matching floor/walls/ceiling, 45-degree corners,
// floor (R=256) / ceiling (R=512) fillets, and chamfered rounded goal mouth / tunnel.
CARL_D CARL_FI int gatherAnalyticSoccarContacts(
    BallArenaContact* contacts,
    const Vec3& center)
{
    int count = 0;
    const float ax = fabsf(center.x);
    const float ay = fabsf(center.y);
    const float sx = center.x >= 0.f ? 1.f : -1.f;
    const float sy = center.y >= 0.f ? 1.f : -1.f;

    float mouthDistOuter = 0.f;
    Vec3 mouthNormalOuter = Vec3::zero();
    float rimX = center.x;
    float rimZ = center.z;
    bpGoalMouthProfile(ax, center.z, sx, 0.f, mouthDistOuter, mouthNormalOuter, rimX, rimZ);
    const bool inGoalOpening = mouthDistOuter > 0.f;

    const float distSide = BP_SIDE_X - ax;
    const float distBack = inGoalOpening ? 1e6f : (BP_BACK_Y - ay);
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

    if (center.z < BP_R_FLOOR && wallDist < BP_R_FLOOR)
    {
        const float u = BP_R_FLOOR - wallDist;
        const float v = BP_R_FLOOR - center.z;
        const float r = sqrtf(u * u + v * v);
        if (r > 1e-4f)
        {
            const Vec3 normal = (wn * u + WORLD_Z * v) * (1.f / r);
            bpPushContact(contacts, count, center, normal, BALL_COLLISION_RADIUS - (BP_R_FLOOR - r));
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
        bpPushContact(contacts, count, center, { -sx, 0.f, 0.f }, BALL_COLLISION_RADIUS - distSide);
        if (!inGoalOpening)
        {
            bpPushContact(contacts, count, center, { 0.f, -sy, 0.f }, BALL_COLLISION_RADIUS - distBack);
        }
        bpPushContact(contacts, count, center, { -sx * SQRT_1_2, -sy * SQRT_1_2, 0.f }, BALL_COLLISION_RADIUS - distCorner);
    }

    if ((inGoalOpening || ay > BP_BACK_Y)
        && ay > (BP_BACK_Y - BALL_COLLISION_RADIUS - BALL_ARENA_CONTACT_BREAK)
        && ax < (BP_GOAL_HALF_WIDTH + BP_GOAL_BEVEL + BALL_COLLISION_RADIUS + BALL_ARENA_CONTACT_BREAK)
        && center.z < (BP_GOAL_HEIGHT + BP_GOAL_BEVEL + BALL_COLLISION_RADIUS + BALL_ARENA_CONTACT_BREAK))
    {
        const float u = ay - BP_BACK_Y;
        const float v = mouthDistOuter;
        if (u >= BP_GOAL_BEVEL)
        {
            bpPushContact(
                contacts,
                count,
                center,
                mouthNormalOuter,
                BALL_COLLISION_RADIUS - (v - BP_GOAL_BEVEL));
        }
        else
        {
            const float t = fminf(fmaxf(0.5f * (u + v), 0.f), BP_GOAL_BEVEL);
            if (t > 0.f && t < BP_GOAL_BEVEL)
            {
                const Vec3 chamferNormal = {
                    mouthNormalOuter.x * SQRT_1_2,
                    -sy * SQRT_1_2,
                    mouthNormalOuter.z * SQRT_1_2,
                };
                const float chamferDist = (v - u) * SQRT_1_2;
                bpPushContact(contacts, count, center, chamferNormal, BALL_COLLISION_RADIUS - chamferDist);
            }
            else
            {
                const float du = u - t;
                const float dv = v - t;
                const float dist = sqrtf(du * du + dv * dv);
                if (dist > 1e-4f)
                {
                    const Vec3 rimNormal = Vec3{
                        mouthNormalOuter.x * dv,
                        sy * du,
                        mouthNormalOuter.z * dv,
                    } * (1.f / dist);
                    bpPushContact(contacts, count, center, rimNormal, BALL_COLLISION_RADIUS - dist);
                }
            }
        }
    }

    return count;
}

CARL_D CARL_FI void ballOnlyTick(
    Vec3& posBT,
    Vec3& velBT,
    Vec3& ang)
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
        const int count = gatherAnalyticSoccarContacts(contacts, pos);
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

constexpr int MAX_HOOPS_PRED_CONTACTS = 14;

CARL_D CARL_FI bool hoopsBallNearRim(const Vec3& pos)
{
    const float ax = fabsf(pos.x);
    const float ay = fabsf(pos.y);
    // Rims & nets (mesh_0..3): |x| <= 1019 + 98.4 && |y| >= 1989 - 98.4 && z <= 398 + 98.4
    return false; // test pure analytic speed
}

CARL_D CARL_FI int gatherAnalyticHoopsContacts(
    BallArenaContact* contacts,
    const Vec3& center)
{
    int count = 0;
    const float r = HOOPS_BALL_COLLISION_RADIUS;
    const float cb = HOOPS_BALL_ARENA_CONTACT_BREAK;
    const float ax = fabsf(center.x);
    const float ay = fabsf(center.y);
    const float sx = center.x >= 0.f ? 1.f : -1.f;
    const float sy = center.y >= 0.f ? 1.f : -1.f;

    const float distSide = HOOPS_SIDE_WALL - ax;
    const float distBack = HOOPS_BACK_WALL - ay;
    const float distCorner = (5500.f - (ax + ay)) * SQRT_1_2;

    float wallDist = distSide;
    Vec3 wn = { -sx, 0.f, 0.f };
    if (distBack < wallDist) { wallDist = distBack; wn = { 0.f, -sy, 0.f }; }
    if (distCorner < wallDist) { wallDist = distCorner; wn = { -sx * SQRT_1_2, -sy * SQRT_1_2, 0.f }; }

    constexpr float R_FLOOR = 256.f;
    constexpr float R_CEIL = 256.f;
    auto push = [&](const Vec3& n, float depth) {
        if (depth > -cb && count < 6) {
            contacts[count++] = { center - n * (r - depth), n * -r, n, depth };
        }
    };

    if (center.z < R_FLOOR && wallDist < R_FLOOR)
    {
        const float u = R_FLOOR - wallDist;
        const float v = R_FLOOR - center.z;
        const float d = sqrtf(u * u + v * v);
        if (d > 1e-4f) push((wn * u + WORLD_Z * v) * (1.f / d), r - (R_FLOOR - d));
    }
    else if (center.z > (HOOPS_CEILING - R_CEIL) && wallDist < R_CEIL)
    {
        const float u = R_CEIL - wallDist;
        const float v = center.z - (HOOPS_CEILING - R_CEIL);
        const float d = sqrtf(u * u + v * v);
        if (d > 1e-4f) push((wn * u - WORLD_Z * v) * (1.f / d), r - (R_CEIL - d));
    }
    else
    {
        push(WORLD_Z, r - center.z);
        push({ 0.f, 0.f, -1.f }, r - (HOOPS_CEILING - center.z));
        push({ -sx, 0.f, 0.f }, r - distSide);
        push({ 0.f, -sy, 0.f }, r - distBack);
        push({ -sx * SQRT_1_2, -sy * SQRT_1_2, 0.f }, r - distCorner);
    }

    // Analytic Hoops rim torus + net wall (matches Dunk House rim/net at y=+-3078, z=365)
    if (ax < 1125.f && ay > 1885.f && center.z < 505.f)
    {
        const float rimCy = sy * (HOOPS_GOAL_SCORE_CENTER_Y / HOOPS_GOAL_SCORE_Y_SCALE);
        const float dx = center.x;
        const float dy = (center.y - rimCy) * HOOPS_GOAL_SCORE_Y_SCALE;
        const float rad = sqrtf(dx * dx + dy * dy);
        constexpr float RIM_R = 755.f;
        constexpr float RIM_Z = 365.f;
        constexpr float RIM_TUBE = 30.f;
        if (rad > 1e-4f)
        {
            const float invR = 1.f / rad;
            const float dr = rad - RIM_R;
            const float dz = center.z - RIM_Z;
            const float tubeDist = sqrtf(dr * dr + dz * dz);
            if (tubeDist > 1e-4f && tubeDist < (r + RIM_TUBE + cb))
            {
                const float invT = 1.f / tubeDist;
                const float nr = dr * invT;
                const float nz = dz * invT;
                Vec3 n = { nr * dx * invR, nr * dy * invR * HOOPS_GOAL_SCORE_Y_SCALE, nz };
                const float nl = n.lenSq();
                if (nl > 1e-8f) push(n * rsqrtf(nl), (r + RIM_TUBE) - tubeDist);
            }
            // Net exterior wall below rim (z < 354, outside hoop cylinder)
            if (center.z < 354.f && dr > 0.f && dr < (r + RIM_TUBE + cb))
            {
                Vec3 n = { dx * invR, dy * invR * HOOPS_GOAL_SCORE_Y_SCALE, 0.f };
                const float nl = n.lenSq();
                if (nl > 1e-8f) push(n * rsqrtf(nl), (r + RIM_TUBE) - dr);
            }
        }
    }
    return count;
}

CARL_D CARL_NI void ballOnlyTickHoopsRimMesh(
    const Vec3& pos,
    const Vec3& dampedBT,
    const Vec3& preSolveBT,
    Vec3& posBT,
    Vec3& velBT,
    Vec3& ang,
    ArenaMesh* __restrict__ arena)
{
    BallArenaContact contacts[8];
    const int count = gatherBallArenaContacts(contacts, pos, arena, 8);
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
        solveBallArenaContacts<8>(body, contacts, count, false, HOOPS_BALL_INV_INERTIA);
        velBT = (body.vel - preSolveVel).lenSq() == 0.f ? preSolveBT : body.vel * .02f;
        posBT = posBT + (body.pushVel * .02f) * PHYS_DT + velBT * PHYS_DT;
        ang = body.ang;
    }
}

CARL_D CARL_FI void ballOnlyTickHoops(
    Vec3& posBT,
    Vec3& velBT,
    Vec3& ang,
    int& hoopsLaunchTicks,
    ArenaMesh* __restrict__ arena)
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

    const Vec3 dampedBT = velBT * powf(1.f - BALL_DRAG, PHYS_DT);
    const Vec3 preSolveBT = dampedBT + (WORLD_GRAVITY * .02f) * PHYS_DT;

    // Fast interior + register-only analytic Hoops SDF outside the rim/net box.
    if (!hoopsBallNearRim(pos))
    {
        const bool interior = fabsf(pos.x) < 2600.f
            && fabsf(pos.y) < 3220.f
            && (fabsf(pos.x) + fabsf(pos.y)) < 5000.f
            && pos.z > 105.f
            && pos.z < 1715.f;
        if (interior)
        {
            velBT = preSolveBT;
            posBT = posBT + velBT * PHYS_DT;
        }
        else
        {
            BallArenaContact contacts[6];
            const int count = gatherAnalyticHoopsContacts(contacts, pos);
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
                solveBallArenaContacts<6>(body, contacts, count, false, HOOPS_BALL_INV_INERTIA);
                velBT = (body.vel - preSolveVel).lenSq() == 0.f ? preSolveBT : body.vel * .02f;
                posBT = posBT + (body.pushVel * .02f) * PHYS_DT + velBT * PHYS_DT;
                ang = body.ang;
            }
        }
    }
    else
    {
        ballOnlyTickHoopsRimMesh(pos, dampedBT, preSolveBT, posBT, velBT, ang, arena);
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
        ballOnlyTick(pBT, vBT, a);

        while (nextOut < BALL_PRED_COUNT && tick == horizons.ticks[nextOut])
        {
            predPosBT[base + nextOut] = pBT;
            predVelBT[base + nextOut] = vBT;
            nextOut++;
        }
    }
}

constexpr int HOOPS_BP_CACHE_EXTRA_TICKS = 256;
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
    int cacheLen,
    int maxTick,
    int advanceTicks,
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
            const int nextOffset = cacheOffset[simIdx] + advanceTicks;
            if (nextOffset >= 0 && nextOffset + maxTick <= cacheLen)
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
    int cacheLen)
{
    // Spread sparse dirty sims across distinct blocks/CUs first (zero intra-wavefront
    // divergence when dirtyCount <= gridDim.x), while keeping 100% occupancy on bulk refills.
    const int idx = threadIdx.x * gridDim.x + blockIdx.x;
    const int count = *dirtyCount;
    if (idx >= count) return;

    const int simIdx = dirtyIndices[idx];
    Vec3 pBT, vBT, a;
    int hoopsLaunchTicks = 0;
    loadBallPredictionState(state, simIdx, pBT, vBT, a, hoopsLaunchTicks);

    const size_t stride = static_cast<size_t>(nSim);
    cachePosBT[simIdx] = pBT;
    cacheVelBT[simIdx] = vBT;
    cacheAng[simIdx] = a;
    cacheLaunch[simIdx] = clampLaunchTicksByte(hoopsLaunchTicks);

    for (int tick = 1; tick <= cacheLen; tick++)
    {
        ballOnlyTickHoops(pBT, vBT, a, hoopsLaunchTicks, arena);
        const size_t slot = static_cast<size_t>(tick) * stride + simIdx;
        cachePosBT[slot] = pBT;
        cacheVelBT[slot] = vBT;
        cacheAng[slot] = a;
        cacheLaunch[slot] = clampLaunchTicksByte(hoopsLaunchTicks);
    }

    cacheOffset[simIdx] = 0;
    cacheValid[simIdx] = 1;
}

__global__ void packBallPredFromCacheKernel(
    const GameState* __restrict__ state,
    const Vec3* __restrict__ cachePosBT,
    const Vec3* __restrict__ cacheVelBT,
    const int* __restrict__ cacheOffset,
    BallPredHorizons horizons,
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
        const size_t slot = static_cast<size_t>(offset + horizons.ticks[k]) * stride + simIdx;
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
