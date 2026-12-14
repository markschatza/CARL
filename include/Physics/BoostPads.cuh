#pragma once

#include "Cuda/Random.cuh"
#include "State/GameState.cuh"

struct BoostPad
{
    Vec3 pos;
    float radius;
    float amount;
    float cooldown;
};

constexpr float SMALL_PAD_RADIUS = 144.f;
constexpr float BIG_PAD_RADIUS = 208.f;
constexpr float BOOST_PAD_HEIGHT = 95.f;
constexpr float SMALL_PAD_AMOUNT = 12.f;
constexpr float BIG_PAD_AMOUNT = 100.f;
constexpr float SMALL_PAD_COOLDOWN = 4.f;
constexpr float BIG_PAD_COOLDOWN = 10.f;

CARL_CONSTEXPR BoostPad BOOST_PADS[NUM_BOOST_PADS] = {
    {{ -3584.f,     0.f, 73.f }, BIG_PAD_RADIUS, BIG_PAD_AMOUNT, BIG_PAD_COOLDOWN},
    {{  3584.f,     0.f, 73.f }, BIG_PAD_RADIUS, BIG_PAD_AMOUNT, BIG_PAD_COOLDOWN},
    {{ -3072.f,  4096.f, 73.f }, BIG_PAD_RADIUS, BIG_PAD_AMOUNT, BIG_PAD_COOLDOWN},
    {{  3072.f,  4096.f, 73.f }, BIG_PAD_RADIUS, BIG_PAD_AMOUNT, BIG_PAD_COOLDOWN},
    {{ -3072.f, -4096.f, 73.f }, BIG_PAD_RADIUS, BIG_PAD_AMOUNT, BIG_PAD_COOLDOWN},
    {{  3072.f, -4096.f, 73.f }, BIG_PAD_RADIUS, BIG_PAD_AMOUNT, BIG_PAD_COOLDOWN},
    {{     0.f, -4240.f, 70.f }, SMALL_PAD_RADIUS, SMALL_PAD_AMOUNT, SMALL_PAD_COOLDOWN},
    {{ -1792.f, -4184.f, 70.f }, SMALL_PAD_RADIUS, SMALL_PAD_AMOUNT, SMALL_PAD_COOLDOWN},
    {{  1792.f, -4184.f, 70.f }, SMALL_PAD_RADIUS, SMALL_PAD_AMOUNT, SMALL_PAD_COOLDOWN},
    {{  -940.f, -3308.f, 70.f }, SMALL_PAD_RADIUS, SMALL_PAD_AMOUNT, SMALL_PAD_COOLDOWN},
    {{   940.f, -3308.f, 70.f }, SMALL_PAD_RADIUS, SMALL_PAD_AMOUNT, SMALL_PAD_COOLDOWN},
    {{     0.f, -2816.f, 70.f }, SMALL_PAD_RADIUS, SMALL_PAD_AMOUNT, SMALL_PAD_COOLDOWN},
    {{ -3584.f, -2484.f, 70.f }, SMALL_PAD_RADIUS, SMALL_PAD_AMOUNT, SMALL_PAD_COOLDOWN},
    {{  3584.f, -2484.f, 70.f }, SMALL_PAD_RADIUS, SMALL_PAD_AMOUNT, SMALL_PAD_COOLDOWN},
    {{ -1788.f, -2300.f, 70.f }, SMALL_PAD_RADIUS, SMALL_PAD_AMOUNT, SMALL_PAD_COOLDOWN},
    {{  1788.f, -2300.f, 70.f }, SMALL_PAD_RADIUS, SMALL_PAD_AMOUNT, SMALL_PAD_COOLDOWN},
    {{ -2048.f, -1036.f, 70.f }, SMALL_PAD_RADIUS, SMALL_PAD_AMOUNT, SMALL_PAD_COOLDOWN},
    {{     0.f, -1024.f, 70.f }, SMALL_PAD_RADIUS, SMALL_PAD_AMOUNT, SMALL_PAD_COOLDOWN},
    {{  2048.f, -1036.f, 70.f }, SMALL_PAD_RADIUS, SMALL_PAD_AMOUNT, SMALL_PAD_COOLDOWN},
    {{ -1024.f,     0.f, 70.f }, SMALL_PAD_RADIUS, SMALL_PAD_AMOUNT, SMALL_PAD_COOLDOWN},
    {{  1024.f,     0.f, 70.f }, SMALL_PAD_RADIUS, SMALL_PAD_AMOUNT, SMALL_PAD_COOLDOWN},
    {{ -2048.f,  1036.f, 70.f }, SMALL_PAD_RADIUS, SMALL_PAD_AMOUNT, SMALL_PAD_COOLDOWN},
    {{     0.f,  1024.f, 70.f }, SMALL_PAD_RADIUS, SMALL_PAD_AMOUNT, SMALL_PAD_COOLDOWN},
    {{  2048.f,  1036.f, 70.f }, SMALL_PAD_RADIUS, SMALL_PAD_AMOUNT, SMALL_PAD_COOLDOWN},
    {{ -1788.f,  2300.f, 70.f }, SMALL_PAD_RADIUS, SMALL_PAD_AMOUNT, SMALL_PAD_COOLDOWN},
    {{  1788.f,  2300.f, 70.f }, SMALL_PAD_RADIUS, SMALL_PAD_AMOUNT, SMALL_PAD_COOLDOWN},
    {{ -3584.f,  2484.f, 70.f }, SMALL_PAD_RADIUS, SMALL_PAD_AMOUNT, SMALL_PAD_COOLDOWN},
    {{  3584.f,  2484.f, 70.f }, SMALL_PAD_RADIUS, SMALL_PAD_AMOUNT, SMALL_PAD_COOLDOWN},
    {{     0.f,  2816.f, 70.f }, SMALL_PAD_RADIUS, SMALL_PAD_AMOUNT, SMALL_PAD_COOLDOWN},
    {{  -940.f,  3308.f, 70.f }, SMALL_PAD_RADIUS, SMALL_PAD_AMOUNT, SMALL_PAD_COOLDOWN},
    {{   940.f,  3308.f, 70.f }, SMALL_PAD_RADIUS, SMALL_PAD_AMOUNT, SMALL_PAD_COOLDOWN},
    {{ -1792.f,  4184.f, 70.f }, SMALL_PAD_RADIUS, SMALL_PAD_AMOUNT, SMALL_PAD_COOLDOWN},
    {{  1792.f,  4184.f, 70.f }, SMALL_PAD_RADIUS, SMALL_PAD_AMOUNT, SMALL_PAD_COOLDOWN},
    {{     0.f,  4240.f, 70.f }, SMALL_PAD_RADIUS, SMALL_PAD_AMOUNT, SMALL_PAD_COOLDOWN}
};

// Exact 20 Hoops (Dunk House) boost pads in RocketSim index order
CARL_CONSTEXPR BoostPad HOOPS_BOOST_PADS[HOOPS_NUM_BOOST_PADS] = {
    {{ -2176.f, -2944.f, 72.f }, BIG_PAD_RADIUS,   BIG_PAD_AMOUNT,   BIG_PAD_COOLDOWN},
    {{  2176.f, -2944.f, 72.f }, BIG_PAD_RADIUS,   BIG_PAD_AMOUNT,   BIG_PAD_COOLDOWN},
    {{     0.f, -2816.f, 64.f }, SMALL_PAD_RADIUS, SMALL_PAD_AMOUNT, SMALL_PAD_COOLDOWN},
    {{ -1280.f, -2304.f, 64.f }, SMALL_PAD_RADIUS, SMALL_PAD_AMOUNT, SMALL_PAD_COOLDOWN},
    {{  1280.f, -2304.f, 64.f }, SMALL_PAD_RADIUS, SMALL_PAD_AMOUNT, SMALL_PAD_COOLDOWN},
    {{ -1536.f, -1024.f, 64.f }, SMALL_PAD_RADIUS, SMALL_PAD_AMOUNT, SMALL_PAD_COOLDOWN},
    {{  1536.f, -1024.f, 64.f }, SMALL_PAD_RADIUS, SMALL_PAD_AMOUNT, SMALL_PAD_COOLDOWN},
    {{  -512.f,  -512.f, 64.f }, SMALL_PAD_RADIUS, SMALL_PAD_AMOUNT, SMALL_PAD_COOLDOWN},
    {{   512.f,  -512.f, 64.f }, SMALL_PAD_RADIUS, SMALL_PAD_AMOUNT, SMALL_PAD_COOLDOWN},
    {{ -2432.f,     0.f, 72.f }, BIG_PAD_RADIUS,   BIG_PAD_AMOUNT,   BIG_PAD_COOLDOWN},
    {{  2432.f,     0.f, 72.f }, BIG_PAD_RADIUS,   BIG_PAD_AMOUNT,   BIG_PAD_COOLDOWN},
    {{  -512.f,   512.f, 64.f }, SMALL_PAD_RADIUS, SMALL_PAD_AMOUNT, SMALL_PAD_COOLDOWN},
    {{   512.f,   512.f, 64.f }, SMALL_PAD_RADIUS, SMALL_PAD_AMOUNT, SMALL_PAD_COOLDOWN},
    {{ -1536.f,  1024.f, 64.f }, SMALL_PAD_RADIUS, SMALL_PAD_AMOUNT, SMALL_PAD_COOLDOWN},
    {{  1536.f,  1024.f, 64.f }, SMALL_PAD_RADIUS, SMALL_PAD_AMOUNT, SMALL_PAD_COOLDOWN},
    {{ -1280.f,  2304.f, 64.f }, SMALL_PAD_RADIUS, SMALL_PAD_AMOUNT, SMALL_PAD_COOLDOWN},
    {{  1280.f,  2304.f, 64.f }, SMALL_PAD_RADIUS, SMALL_PAD_AMOUNT, SMALL_PAD_COOLDOWN},
    {{     0.f,  2816.f, 64.f }, SMALL_PAD_RADIUS, SMALL_PAD_AMOUNT, SMALL_PAD_COOLDOWN},
    {{ -2176.f,  2944.f, 72.f }, BIG_PAD_RADIUS,   BIG_PAD_AMOUNT,   BIG_PAD_COOLDOWN},
    {{  2176.f,  2944.f, 72.f }, BIG_PAD_RADIUS,   BIG_PAD_AMOUNT,   BIG_PAD_COOLDOWN}
};

CARL_HD CARL_FI BoostPad getBoostPad(GameMode mode, int padIdx)
{
    return mode == GAME_MODE_HOOPS ? HOOPS_BOOST_PADS[padIdx] : BOOST_PADS[padIdx];
}

CARL_D CARL_FI bool insideBoostPad(
    const Vec3& carPos,
    const BoostPad& pad)
{
    const float dx = carPos.x - pad.pos.x;
    const float dy = carPos.y - pad.pos.y;
    const float distSq = dx * dx + dy * dy;

    return distSq < pad.radius * pad.radius
        && fabsf(carPos.z - pad.pos.z) < BOOST_PAD_HEIGHT;
}

CARL_D CARL_FI void processBoostPad(
    GameState* __restrict__ state,
    int slotIdx)
{
    const int nPads = state->nBoostPads;
    const int simIdx = slotIdx / nPads;
    const int padIdx = slotIdx - simIdx * nPads;

    float cooldown = state->boostPadCooldowns[slotIdx];
    if (cooldown > 0.f)
    {
        cooldown = fmaxf(cooldown - PHYS_DT, 0.f);
        state->boostPadCooldowns[slotIdx] = cooldown;
    }
    if (cooldown > 0.f) return;

    const BoostPad pad = getBoostPad(state->gameMode, padIdx);
    const int nCars = state->nCars;
    const int carBase = simIdx * nCars;
    int lockedCar = -1;

    uint32_t rng = hash32((uint32_t)state->seed)
                 ^ hash32((uint32_t)simIdx)
                 ^ hash32((uint32_t)state->laneTick(simIdx))
                 ^ hash32((uint32_t)padIdx);

    // The last colliding car in permuted order owns the pad.
    if (nCars <= 8)
    {
        int order[8];
        for (int i = 0; i < nCars; i++) order[i] = i;
        for (int i = nCars - 1; i > 0; i--)
        {
            rng = hash32(rng);
            const int j = (int)(rng % (uint32_t)(i + 1));
            const int tmp = order[i];
            order[i] = order[j];
            order[j] = tmp;
        }
        for (int k = 0; k < nCars; k++)
        {
            const int carIdx = carBase + order[k];
            if (__ldg(&state->cars.isDemoed[carIdx])) continue;

            const Vec3 carPos = Vec3::ldg(state->cars.pos[carIdx]);
            if (insideBoostPad(carPos, pad)) lockedCar = carIdx;
        }
    }
    else
    {
        const bool rev = (rng & 1u) != 0;
        for (int k = 0; k < nCars; k++)
        {
            const int carOffset = rev ? (nCars - 1 - k) : k;
            const int carIdx = carBase + carOffset;
            if (__ldg(&state->cars.isDemoed[carIdx])) continue;

            const Vec3 carPos = Vec3::ldg(state->cars.pos[carIdx]);
            if (insideBoostPad(carPos, pad)) lockedCar = carIdx;
        }
    }

    if (lockedCar < 0) return;

    CarInternalState& car = state->cars.internal[lockedCar];
    if (car.boost >= BOOST_MAX) return;

    car.boost = fminf(car.boost + pad.amount, BOOST_MAX);
    state->boostPadCooldowns[slotIdx] = pad.cooldown;
}
