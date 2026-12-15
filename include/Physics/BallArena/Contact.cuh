#pragma once

/* Collision routines below contain altered CUDA adaptations of Bullet's
   sphere/triangle, internal-edge, and manifold algorithms.

   Bullet Continuous Collision Detection and Physics Library
   Copyright (c) 2003-2009 Erwin Coumans http://bulletphysics.org

   This software is provided 'as-is', without any express or implied warranty.
   In no event will the authors be held liable for any damages arising from the
   use of this software. Permission is granted to anyone to use this software
   for any purpose, including commercial applications, and to alter it and
   redistribute it freely, subject to the following restrictions:
   1. The origin of this software must not be misrepresented; you must not claim
      that you wrote the original software. If you use this software in a
      product, an acknowledgment in the product documentation would be
      appreciated but is not required.
   2. Altered source versions must be plainly marked as such, and must not be
      misrepresented as being the original software.
   3. This notice may not be removed or altered from any source distribution.
*/

#include <cassert>

#include "AABB.cuh"
#include "Arena/ArenaMesh.cuh"
#include "Cuda/Math.cuh"
#include "RLConstants.cuh"
#include "State/GameState.cuh"
#include "State/Workspace.cuh"

// Capacity for four manifold points per native mesh (16 meshes), plus four
// arena planes. Keep the contact and solver row arrays sized consistently.
constexpr int MAX_BALL_ARENA_CONTACTS = 68;

// Contact separation threshold in Unreal units: contacts farther apart are
// discarded and the same margin expands the broadphase query. This is an
// existing physics-port tuning value; its original derivation is undocumented.
constexpr float BALL_ARENA_CONTACT_BREAK = 1.905f;

struct BallArenaContact
{
    Vec3 point;
    Vec3 relPos;
    Vec3 normal;
    float depth;
    int triangle;
    Vec3 reductionPos;
};

CARL_D CARL_FI Vec3 closestPointOnBallArenaEdge(
    const Vec3& point,
    const Vec3& start,
    const Vec3& end)
{
    const Vec3 edge = end - start;
    const float t = clampf((point - start).dot(edge) / edge.lenSq(), 0.f, 1.f);

    return start + edge * t;
}

CARL_D CARL_FI bool clampBallArenaNormal(
    const Vec3& edgeAxis,
    const Vec3& faceNormal,
    const Vec3& contactNormal,
    float edgeAngle,
    Vec3& clampedNormal)
{
    Vec3 edgeCross = edgeAxis.cross(faceNormal);
    const float crossLenSq = edgeCross.lenSq();

    if (crossLenSq <= 1e-12f) return false;

    edgeCross = edgeCross * rsqrtf(crossLenSq);

    const float currentAngle = atan2f(
        contactNormal.dot(edgeCross),
        contactNormal.dot(faceNormal));
    const bool outside = edgeAngle < 0.f
        ? currentAngle < edgeAngle
        : currentAngle > edgeAngle;

    if (!outside) return false;

    clampedNormal = rotateAroundAxis(
        contactNormal, edgeAxis, edgeAngle - currentAngle);

    return true;
}

// Both mesh formats select edges the same way, but use different winding and
// metadata when correcting the normal afterwards.
CARL_D CARL_FI int closestBallArenaInternalEdge(
    const Vec3& point,
    const Tri& tri,
    const Vec3& angles,
    float maxDistSq)
{
    int bestEdge = -1;
    float bestDistSq = maxDistSq;

    const Vec3 verts[3] = { tri.v0, tri.v1, tri.v2 };
    for (int edge = 0; edge < 3; edge++)
    {
        if (fabsf(angles[edge]) >= BOUNDARY_EDGE_ANGLE) continue;

        const Vec3 nearest = closestPointOnBallArenaEdge(
            point, verts[edge], verts[(edge + 1) % 3]);
        const float distSq = (point - nearest).lenSq();

        if (distSq < bestDistSq)
        {
            bestDistSq = distSq;
            bestEdge = edge;
        }
    }

    return bestEdge;
}

CARL_D CARL_NI void adjustBallArenaEdgeNormal(
    BallArenaContact& contact,
    const Vec3& point,
    const Tri& tri,
    const Vec3& angles)
{
    // Bullet's 0.1 m edge-distance threshold, in squared UU.
    const int bestEdge = closestBallArenaInternalEdge(point, tri, angles, 25.f);
    if (bestEdge < 0) return;

    const Vec3 verts[3] = { tri.v0, tri.v1, tri.v2 };
    Vec3 faceNormal = (tri.v1 - tri.v0).cross(tri.v2 - tri.v0).norm();

    const float angle = angles[bestEdge];
    if (angle == 0.f)
    {
        if (faceNormal.dot(contact.normal) >= 0.f)
            contact.normal = faceNormal;
        return;
    }

    const float side = angle > 0.f ? 1.f : -1.f;
    const Vec3 edgeAxis = (verts[(bestEdge + 1) % 3] - verts[bestEdge]).norm();
    const Vec3 normalA = faceNormal * side;
    const Vec3 normalB = rotateAroundAxis(faceNormal, edgeAxis, angle) * side;

    if (contact.normal.dot(normalA) < 0.f
        && contact.normal.dot(normalB) < 0.f)
    {
        if (faceNormal.dot(contact.normal) >= 0.f)
            contact.normal = faceNormal;
        return;
    }

    Vec3 clamped;
    if (clampBallArenaNormal(
        edgeAxis, normalA, contact.normal, angle, clamped)
        && clamped.dot(faceNormal) > 0.f)
    {
        contact.normal = clamped.norm();
    }
}

CARL_D CARL_FI void adjustNativeBallEdgeNormal(
    BallArenaContact& contact,
    const Tri& tri,
    const Vec3& angles,
    int flags,
    float edgeDistance = 5.f)
{
    const Vec3 verts[3] = { tri.v0, tri.v1, tri.v2 };
    const int bestEdge = closestBallArenaInternalEdge(
        contact.point, tri, angles, edgeDistance * edgeDistance);
    if (bestEdge < 0) return;

    const Vec3 faceNormal = (tri.v1 - tri.v0).cross(tri.v2 - tri.v0).norm();
    const Vec3 edgeDir = (verts[bestEdge] - verts[(bestEdge + 1) % 3]).norm();
    const float angle = angles[bestEdge];
    bool concave = angle == 0.f;

    if (!concave)
    {
        const float sign = (flags & (1 << bestEdge)) ? 1.f : -1.f;
        Vec3 otherNormal = rotateAroundAxis(faceNormal, edgeDir, angle);
        if (flags & (1 << (bestEdge + 3))) otherNormal = otherNormal.neg();

        concave = contact.normal.dot(faceNormal * sign) < 0.f
               && contact.normal.dot(otherNormal * sign) < 0.f;

        if (!concave)
        {
            Vec3 clamped;
            if (clampBallArenaNormal(edgeDir, faceNormal * sign, contact.normal, angle, clamped)
                && clamped.dot(faceNormal) > 0.f)
            {
                contact.normal = clamped;
            }
        }
    }

    if (concave && faceNormal.dot(contact.normal) >= 0.f)
    {
        contact.normal = faceNormal;
    }
}

CARL_D CARL_FI Vec3 closestPointOnTriangle(
    const Vec3& p,
    const Vec3& a,
    const Vec3& b,
    const Vec3& c)
{
    const Vec3 ab = b - a;
    const Vec3 ac = c - a;

    // Test vertex A, then vertex B and edge AB.
    const Vec3 ap = p - a;
    const float abAp = ab.dot(ap);
    const float acAp = ac.dot(ap);
    if (abAp <= 0.f && acAp <= 0.f) return a;

    const Vec3 bp = p - b;
    const float abBp = ab.dot(bp);
    const float acBp = ac.dot(bp);
    if (abBp >= 0.f && acBp <= abBp) return b;

    const float weightC = abAp * acBp - abBp * acAp;
    if (weightC <= 0.f && abAp >= 0.f && abBp <= 0.f)
    {
        return a + ab * (abAp / (abAp - abBp));
    }

    // Test vertex C, then edges AC and BC.
    const Vec3 cp = p - c;
    const float abCp = ab.dot(cp);
    const float acCp = ac.dot(cp);
    if (acCp >= 0.f && abCp <= acCp) return c;

    const float weightB = abCp * acAp - abAp * acCp;
    if (weightB <= 0.f && acAp >= 0.f && acCp <= 0.f)
    {
        return a + ac * (acAp / (acAp - acCp));
    }

    const float weightA = abBp * acCp - abCp * acBp;
    if (weightA <= 0.f && acBp >= abBp && abCp >= acCp)
    {
        const float edge = acBp - abBp;
        return b + (c - b) * (edge / (edge + abCp - acCp));
    }

    // The closest point lies inside the face; use barycentric weights.
    const float inv = 1.f / (weightA + weightB + weightC);
    return a + ab * (weightB * inv) + ac * (weightC * inv);
}

CARL_D CARL_FI bool sphereTriangleContact(
    BallArenaContact& contact,
    const Vec3& center,
    float radius,
    const Tri& tri,
    float contactBreak = BALL_ARENA_CONTACT_BREAK)
{
    const float contactRadius = radius + contactBreak;
    const AABB sphereBox = sphereAABB(center, contactRadius + 1e-3f);
    const AABB triBox = triAABB(tri.v0, tri.v1, tri.v2);

    if (!testAABBOverlap(sphereBox, triBox)) return false;

    const Vec3 point = closestPointOnTriangle(
        center, tri.v0, tri.v1, tri.v2);
    const Vec3 delta = center - point;
    const float distSq = delta.lenSq();

    if (distSq >= contactRadius * contactRadius)
        return false;

    Vec3 normal = (tri.v1 - tri.v0).cross(tri.v2 - tri.v0);
    const float normalLenSq = normal.lenSq();
    
    if (normalLenSq < 1e-12f) return false;

    normal = normal * rsqrtf(normalLenSq);
    if (distSq > 1e-8f && normal.dot(delta) < 0.f)
    {
        normal = normal.neg();
    }
    if (distSq > 1e-8f)
        normal = delta * rsqrtf(distSq);

    contact.point = point;
    contact.relPos = normal * -radius;
    contact.normal = normal;
    contact.depth = distSq > 1e-8f
        ? radius - sqrtf(distSq)
        : radius;

    return true;
}

CARL_D CARL_FI bool nativeSphereTriangleContact(
    BallArenaContact& contact,
    const Vec3& center,
    const Tri& tri,
    float ballRadius = BALL_COLLISION_RADIUS,
    float contactBreak = BALL_ARENA_CONTACT_BREAK)
{
    const float radius = ballRadius * .02f;
    const float extent = radius + contactBreak * .02f;

    // Exact AABB reject before cross products and sqrtf
    if (fmaxf(tri.v0.x, fmaxf(tri.v1.x, tri.v2.x)) < center.x - extent
        || fminf(tri.v0.x, fminf(tri.v1.x, tri.v2.x)) > center.x + extent
        || fmaxf(tri.v0.y, fmaxf(tri.v1.y, tri.v2.y)) < center.y - extent
        || fminf(tri.v0.y, fminf(tri.v1.y, tri.v2.y)) > center.y + extent
        || fmaxf(tri.v0.z, fmaxf(tri.v1.z, tri.v2.z)) < center.z - extent
        || fminf(tri.v0.z, fminf(tri.v1.z, tri.v2.z)) > center.z + extent)
        return false;

    // Reject degenerate triangles and distant planes
    const Vec3 edge01 = tri.v1 - tri.v0;
    const Vec3 edge02 = tri.v2 - tri.v0;
    const Vec3 centerOffset = center - tri.v0;
    const Vec3 faceNormal = edge01.cross(edge02);
    const float normalLenSq = faceNormal.lenSq();

    if (normalLenSq < 1e-14f) return false;

    Vec3 normal = faceNormal * (1.f / sqrtf(normalLenSq));
    float planeDistance = centerOffset.dot(normal);

    if (planeDistance < 0.f)
    {
        planeDistance = -planeDistance;
        normal = normal.neg();
    }

    if (planeDistance >= extent) return false;

    // Project onto the face when inside, otherwise use the nearest edge
    const float gamma = edge01.cross(centerOffset).dot(faceNormal) / normalLenSq;
    const float beta = centerOffset.cross(edge02).dot(faceNormal) / normalLenSq;
    const float alpha = 1.f - gamma - beta;

    const bool inside = alpha >= 0.f && alpha <= 1.f
        && beta >= 0.f && beta <= 1.f
        && gamma >= 0.f && gamma <= 1.f;

    contact.point = inside ? center - normal * planeDistance
                           : closestPointOnTriangle(center, tri.v0, tri.v1, tri.v2);
    const Vec3 delta = center - contact.point;
    const float distSq = delta.lenSq();

    if (distSq >= extent * extent) return false;

    const float distance = sqrtf(distSq);
    contact.normal = distSq > FLOAT_EPSILON ? delta * (1.f / distance) : normal;
    contact.depth = distSq > FLOAT_EPSILON ? radius - distance : radius;
    contact.relPos = (contact.point - contact.normal * contact.depth) - center;
    contact.reductionPos = contact.relPos;

    return true;
}

CARL_D CARL_FI int ballContactReplacement(
    const BallArenaContact* contacts,
    const BallArenaContact& candidate)
{
    // Find the deepest contact among the existing points and the candidate
    int deepest = -1;
    float depth = candidate.depth;

    for (int i = 0; i < 4; i++)
    {
        if (contacts[i].depth > depth)
        {
            deepest = i;
            depth = contacts[i].depth;
        }
    }

    // Choose the replacement that gives the widest contact spread
    float areaSq[4] = { 0, 0, 0, 0 };
    const Vec3 position = candidate.reductionPos;

    if (deepest != 0)
    {
        areaSq[0] = (position - contacts[1].reductionPos)
            .cross(contacts[3].reductionPos - contacts[2].reductionPos).lenSq();
    }
    if (deepest != 1)
    {
        areaSq[1] = (position - contacts[0].reductionPos)
            .cross(contacts[3].reductionPos - contacts[2].reductionPos).lenSq();
    }
    if (deepest != 2)
    {
        areaSq[2] = (position - contacts[0].reductionPos)
            .cross(contacts[3].reductionPos - contacts[1].reductionPos).lenSq();
    }
    if (deepest != 3)
    {
        areaSq[3] = (position - contacts[0].reductionPos)
            .cross(contacts[2].reductionPos - contacts[1].reductionPos).lenSq();
    }

    int best = 0;
    for (int i = 1; i < 4; i++)
    {
        if (areaSq[i] > areaSq[best]) best = i;
    }

    return best;
}

CARL_D CARL_FI bool makeBallArenaContact(
    BallArenaContact& contact,
    const Vec3& center,
    int triIdx,
    ArenaMesh* arena)
{
    if (arena->hasNativeMetadata)
    {
        const Tri tri = {
            arena->nativeV0[triIdx], arena->nativeV1[triIdx], arena->nativeV2[triIdx]
        };

        if (!nativeSphereTriangleContact(
            contact, center * .02f, tri, arena->ballRadius, arena->ballArenaContactBreak))
            return false;
    }
    else
    {
        if (!sphereTriangleContact(
            contact, center, arena->ballRadius, arena->ldg(triIdx), arena->ballArenaContactBreak))
            return false;

        contact.reductionPos = contact.relPos;
    }

    contact.triangle = triIdx;

    return true;
}

CARL_D CARL_FI void adjustBallArenaContact(
    BallArenaContact& contact,
    const Vec3& center,
    int triIdx,
    ArenaMesh* arena)
{
    if (arena->hasNativeMetadata)
    {
        const Tri tri = {
            arena->nativeV0[triIdx], arena->nativeV1[triIdx], arena->nativeV2[triIdx]
        };

        adjustNativeBallEdgeNormal(
            contact, tri, arena->nativeEdgeAngles[triIdx], arena->nativeEdgeFlags[triIdx], .1f);
        contact.point = center * .02f + contact.relPos + contact.normal * contact.depth;
    }
    else
    {
        adjustBallArenaEdgeNormal(
            contact, contact.point, arena->ldg(triIdx), arena->triAngs[triIdx]);
        contact.point = center + contact.relPos + contact.normal * contact.depth;
    }
}

CARL_D CARL_FI int finishNativeBallArenaContacts(
    BallArenaContact* contacts,
    int count,
    const Vec3& center,
    ArenaMesh* arena,
    int maxContacts = MAX_BALL_ARENA_CONTACTS)
{
    // Convert native contacts back to Unreal units
    for (int i = 0; i < count; i++)
    {
        contacts[i].point = contacts[i].point * 50.f;
        contacts[i].relPos = contacts[i].relPos * 50.f;
        contacts[i].depth *= 50.f;
    }

    const float radius = arena->ballRadius;
    const float contactBreak = arena->ballArenaContactBreak;

    // Add contacts for the analytic arena planes
    for (int plane = 0; plane < arena->numAnalyticPlanes; plane++)
    {
        const Vec3 normal = arena->planeNormals[plane];
        const float depth = radius - (normal.dot(center) - arena->planeOffsets[plane]);

        if (depth > -contactBreak && count < maxContacts)
        {
            contacts[count++] = {
                center - normal * (radius - depth),
                normal * -radius,
                normal, depth
            };
        }
    }

    return count;
}

CARL_D CARL_FI void ballArenaBroadPhase(
    GameState* __restrict__ state,
    Workspace* __restrict__ space,
    ArenaMesh* __restrict__ arena,
    int simIdx,
    bool includeSleeping)
{
    space->ballHit.hitCount[simIdx] = 0;

    const bool sleeping = state->ball.vel[simIdx].lenSq() == 0.f
        && state->ball.ang[simIdx].lenSq() == 0.f;

    if (arena->hasNativeMetadata || (sleeping && !includeSleeping))
    {
        space->bp.numTris[state->nTotalCars + simIdx] = 0;
        return;
    }

    const int cellIdx = arena->cell3DToFlatIdx(
        arena->aabbToCell3D(state->ball.pos[simIdx]));
    const int start = __ldg(&arena->ballPrefix[cellIdx]);
    const int stop = __ldg(&arena->ballPrefix[cellIdx + 1]);

    space->ballHit.cellStart[simIdx] = start;
    space->bp.numTris[state->nTotalCars + simIdx] = stop - start;
}

CARL_D CARL_NI int gatherDefaultBallArenaContacts(
    BallArenaContact* contacts,
    const Vec3& center,
    ArenaMesh* arena)
{
    const int cellIdx = arena->cell3DToFlatIdx(arena->aabbToCell3D(center));
    const int start = __ldg(&arena->ballPrefix[cellIdx]);
    const int stop = __ldg(&arena->ballPrefix[cellIdx + 1]);
    if (start >= stop) return 0;

    int count = 0;

    for (int cursor = start; cursor < stop; cursor++)
    {
        const int triIdx = __ldg(&arena->ballTriIdx[cursor]);
        BallArenaContact contact;

        if (!sphereTriangleContact(contact, center, BALL_COLLISION_RADIUS, arena->ldg(triIdx)))
            continue;

        contact.reductionPos = contact.relPos;
        contact.triangle = triIdx;

        int slot;
        if (count < 4)
        {
            slot = count++;
        }
        else
        {
            slot = ballContactReplacement(contacts, contact);
        }

        adjustBallArenaEdgeNormal(
            contact, contact.point, arena->ldg(triIdx), arena->triAngs[triIdx]);
        contact.point = center + contact.relPos + contact.normal * contact.depth;
        contacts[slot] = contact;
    }

    return count;
}

CARL_D CARL_FI int gatherPrecomputedBallArenaContacts(
    BallArenaContact* contacts,
    const Vec3& center,
    int ballIdx,
    Workspace* space,
    ArenaMesh* arena)
{
    const int hitCount = __ldg(&space->ballHit.hitCount[ballIdx]);
    if (hitCount == 0) return 0;

    if (hitCount > MAX_BALL_ARENA_HITS)
    {
        return gatherDefaultBallArenaContacts(contacts, center, arena);
    }

    int tris[MAX_BALL_ARENA_HITS];
    const int base = ballIdx * MAX_BALL_ARENA_HITS;

    // Sort hit triangle indices ascending so manifold reduction order matches
    // the sorted broadphase cell scan bit-for-bit.
    for (int i = 0; i < hitCount; i++)
    {
        const int key = __ldg(&space->ballHit.hitTris[base + i]);
        int j = i - 1;

        while (j >= 0 && tris[j] > key)
        {
            tris[j + 1] = tris[j];
            j--;
        }

        tris[j + 1] = key;
    }

    int count = 0;

    for (int i = 0; i < hitCount; i++)
    {
        const int triIdx = tris[i];
        BallArenaContact contact;

        if (!sphereTriangleContact(contact, center, BALL_COLLISION_RADIUS, arena->ldg(triIdx)))
            continue;

        contact.reductionPos = contact.relPos;
        contact.triangle = triIdx;

        int slot;
        if (count < 4)
        {
            slot = count++;
        }
        else
        {
            slot = ballContactReplacement(contacts, contact);
        }

        adjustBallArenaEdgeNormal(
            contact, contact.point, arena->ldg(triIdx), arena->triAngs[triIdx]);
        contact.point = center + contact.relPos + contact.normal * contact.depth;
        contacts[slot] = contact;
    }

    return count;
}

CARL_D CARL_FI int gatherBallArenaContacts(
    BallArenaContact* contacts,
    const Vec3& center,
    ArenaMesh* arena,
    int maxContacts = MAX_BALL_ARENA_CONTACTS)
{
    const float radius = arena->ballRadius;
    const Vec3 extent = Vec3::fill(radius + arena->ballArenaContactBreak);
    const Int3 cellLo = arena->aabbToBallCell3D(center - extent);
    const Int3 cellHi = arena->aabbToBallCell3D(center + extent);

    constexpr float diameter = 2.f * (BALL_COLLISION_RADIUS + BALL_ARENA_CONTACT_BREAK);
    constexpr float hoopsDiameter = 2.f * (HOOPS_BALL_COLLISION_RADIUS + HOOPS_BALL_ARENA_CONTACT_BREAK);
    static_assert(
        diameter <= 2.f * CELL_SIZE.x &&
        diameter <= 2.f * CELL_SIZE.y &&
        diameter <= 2.f * CELL_SIZE.z);
    static_assert(
        hoopsDiameter <= 2.f * HOOPS_BALL_CELL_SIZE.x &&
        hoopsDiameter <= 2.f * HOOPS_BALL_CELL_SIZE.y &&
        hoopsDiameter <= 2.f * HOOPS_BALL_CELL_SIZE.z);

    if (arena->hasNativeMetadata)
    {
        constexpr int MAX_HIT_TRIS = 64;
        int hitTris[MAX_HIT_TRIS];
        int hitKeys[MAX_HIT_TRIS];
        int nHits = 0;

        const Vec3 centerBT = center * .02f;
        const float extentBT = (radius + arena->ballArenaContactBreak) * .02f;
        const Vec3 loBT = centerBT - Vec3::fill(extentBT);
        const Vec3 hiBT = centerBT + Vec3::fill(extentBT);

        for (int z = cellLo.z; z <= cellHi.z; z++)
        for (int y = cellLo.y; y <= cellHi.y; y++)
        for (int x = cellLo.x; x <= cellHi.x; x++)
        {
            const int cellIdx = arena->ballCell3DToFlatIdx({ x, y, z });
            const int cStart = arena->ballPrefix[cellIdx];
            const int cEnd = arena->ballPrefix[cellIdx + 1];

            for (int idx = cStart; idx < cEnd; idx++)
            {
                const int triIdx = arena->ballTriIdx[idx];
                const Vec3 v0 = arena->nativeV0[triIdx];
                const Vec3 v1 = arena->nativeV1[triIdx];
                const Vec3 v2 = arena->nativeV2[triIdx];

                if (fmaxf(v0.x, fmaxf(v1.x, v2.x)) < loBT.x
                    || fminf(v0.x, fminf(v1.x, v2.x)) > hiBT.x
                    || fmaxf(v0.y, fmaxf(v1.y, v2.y)) < loBT.y
                    || fminf(v0.y, fminf(v1.y, v2.y)) > hiBT.y
                    || fmaxf(v0.z, fmaxf(v1.z, v2.z)) < loBT.z
                    || fminf(v0.z, fminf(v1.z, v2.z)) > hiBT.z)
                    continue;

                const int current = arena->nativeMesh[triIdx];
                if (current < 0) continue;

                bool dup = false;
                for (int h = 0; h < nHits; h++)
                {
                    if (hitTris[h] == triIdx)
                    {
                        dup = true;
                        break;
                    }
                }
                if (dup) continue;

                BallArenaContact tmp;
                if (!nativeSphereTriangleContact(
                    tmp, centerBT, { v0, v1, v2 }, radius, arena->ballArenaContactBreak))
                    continue;

                const int key = current * 10000 + arena->nativeOrder[triIdx];
                if (nHits < MAX_HIT_TRIS)
                {
                    int pos = nHits++;
                    while (pos > 0 && hitKeys[pos - 1] > key)
                    {
                        hitKeys[pos] = hitKeys[pos - 1];
                        hitTris[pos] = hitTris[pos - 1];
                        pos--;
                    }
                    hitKeys[pos] = key;
                    hitTris[pos] = triIdx;
                }
            }
        }

        int count = 0;
        int mesh = -1;
        int base = 0;
        int localCount = 0;
        const int meshCap = maxContacts - arena->numAnalyticPlanes;

        for (int h = 0; h < nHits; h++)
        {
            const int triIdx = hitTris[h];
            const int current = arena->nativeMesh[triIdx];
            BallArenaContact contact;
            if (!makeBallArenaContact(contact, center, triIdx, arena)) continue;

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
                slot = ballContactReplacement(contacts + base, contact);
            }

            adjustBallArenaContact(contact, center, triIdx, arena);
            contacts[base + slot] = contact;
        }

        return finishNativeBallArenaContacts(contacts, count, center, arena, maxContacts);
    }

    const int cellIdx = arena->cell3DToFlatIdx(arena->aabbToCell3D(center));
    const int start = __ldg(&arena->ballPrefix[cellIdx]);
    const int stop = __ldg(&arena->ballPrefix[cellIdx + 1]);

    int count = 0;
    int mesh = -1;
    int base = 0;
    int localCount = 0;
    const int meshCap = arena->hasNativeMetadata
        ? maxContacts - arena->numAnalyticPlanes
        : maxContacts;

    // Reduce contacts separately for each native mesh
    for (int cursor = start; cursor < stop; cursor++)
    {
        const int triIdx = __ldg(&arena->ballTriIdx[cursor]);
        const int current = __ldg(&arena->nativeMesh[triIdx]);

        if (arena->hasNativeMetadata && current < 0) continue;

        BallArenaContact contact;

        if (!makeBallArenaContact(contact, center, triIdx, arena)) continue;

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
            slot = ballContactReplacement(contacts + base, contact);
        }

        adjustBallArenaContact(contact, center, triIdx, arena);
        contacts[base + slot] = contact;
    }

    return arena->hasNativeMetadata
        ? finishNativeBallArenaContacts(contacts, count, center, arena, maxContacts)
        : count;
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
            // Net wall below rim (z < 354, exterior and interior hoop cylinder)
            if (center.z < 354.f && fabsf(dr) < (r + RIM_TUBE + cb))
            {
                const float sideSign = dr >= 0.f ? 1.f : -1.f;
                Vec3 n = { sideSign * dx * invR, sideSign * dy * invR * HOOPS_GOAL_SCORE_Y_SCALE, 0.f };
                const float nl = n.lenSq();
                if (nl > 1e-8f) push(n * rsqrtf(nl), (r + RIM_TUBE) - fabsf(dr));
            }
        }
    }
    return count;
}
