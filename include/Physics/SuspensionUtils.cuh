#pragma once

#include "../RLConstants.cuh"

CARL_HD CARL_FI Vec3 suspConnection(int wheel, const CarHitboxParams& hb)
{
    const float x = wheel < 2 ? hb.frontSuspX : hb.backSuspX;
    const float absY = wheel < 2 ? hb.frontSuspY : hb.backSuspY;
    const float y = wheel & 1 ? -absY : absY;
    return { x, y, 0.f };
}

CARL_HD CARL_FI float suspRayLength(int wheel, const CarHitboxParams& hb)
{
    return wheel < 2 ? hb.frontSuspRayLen : hb.backSuspRayLen;
}

CARL_HD CARL_FI float suspRadius(int wheel, const CarHitboxParams& hb)
{
    return wheel < 2 ? hb.frontWheelRadius : hb.backWheelRadius;
}

CARL_HD CARL_FI float suspRestLength(int wheel, const CarHitboxParams& hb)
{
    return wheel < 2 ? hb.frontSuspRest : hb.backSuspRest;
}

CARL_HD CARL_FI float suspForceScale(int wheel)
{
    return wheel < 2 ? SUSP_FORCE_SCALE_FRONT : SUSP_FORCE_SCALE_BACK;
}
