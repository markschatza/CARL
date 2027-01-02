#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <vector>

#include "Cuda/DeviceArray.cuh"

#include "Arena/ArenaMesh.cuh"
#include "Arena/ObjLoader.cuh"
#include "Arena/TriMesh.cuh"
#include "Arena/BroadPhaseGrid.cuh"
#include "Arena/EdgeInfo.cuh"

namespace
{
struct HoopsHostGeometry
{
    std::vector<Vec3> verts;
    std::vector<Int3> tris;
    std::vector<Vec3> norms;
    std::vector<Vec3> aabbMin;
    std::vector<Vec3> aabbMax;
    std::vector<Int3> cellLow;
    std::vector<int>  carTriIdx;
    std::vector<int>  ballTriIdx;
    std::vector<int>  prefix;
    std::vector<int>  ballPrefix;
    std::vector<Vec3> triAngs;
    std::vector<Vec3> nativeAngles;
    std::vector<int>  nativeFlags;
    std::vector<int>  nativeMesh;
    std::vector<int>  nativeOrder;
    std::vector<Vec3> nativeVerts[3];
};

HoopsHostGeometry buildHoopsGeometry()
{
    const auto groups = parseGroupedObj("CARL_HOOPS_ARENA_OBJ", "hoops_arena.obj");
    HoopsHostGeometry g;

    for (const ObjMeshGroup& group : groups)
    {
        const int vertOffset = (int)g.verts.size();
        const auto groupNorms = triNormals(group.verts, group.tris);
        const auto [groupMin, groupMax] = triBounds(group.verts, group.tris);
        const auto groupAngles = buildEdgeAngles(group.verts, group.tris, groupNorms);

        g.verts.insert(g.verts.end(), group.verts.begin(), group.verts.end());

        for (int i = 0; i < (int)group.tris.size(); i++)
        {
            const Int3 localTri = group.tris[i];
            const Int3 globalTri = {
                localTri.x + vertOffset,
                localTri.y + vertOffset,
                localTri.z + vertOffset
            };
            g.tris.push_back(globalTri);
            g.norms.push_back(groupNorms[i]);
            g.aabbMin.push_back(groupMin[i]);
            g.aabbMax.push_back(groupMax[i]);
            g.triAngs.push_back(groupAngles[i]);

            // Convert per-mesh edge angles (edge = end - start) to Bullet's native
            // convention (edgeDir = start - end, bit e = convex edge).
            Vec3 nAng = Vec3::fill(BOUNDARY_EDGE_ANGLE);
            int nFlag = 0;
            for (int e = 0; e < 3; e++)
            {
                const float a = groupAngles[i][e];
                if (fabsf(a) < BOUNDARY_EDGE_ANGLE)
                {
                    nAng[e] = -a;
                    if (a > 0.f) nFlag |= (1 << e);
                }
            }
            g.nativeAngles.push_back(nAng);
            g.nativeFlags.push_back(nFlag);
            g.nativeMesh.push_back(group.meshId);
            g.nativeOrder.push_back(group.meshId >= 0 ? i : -1);

            for (int j = 0; j < 3; j++)
            {
                g.nativeVerts[j].push_back(
                    group.verts[triangleVertex(localTri, j)] * .02f);
            }
        }
    }

    g.cellLow = triCellLows(g.aabbMin, HOOPS_ARENA_MIN, HOOPS_GRID_DIMS, HOOPS_CELL_SIZE);

    // Build the car broadphase grid, excluding Hoops net meshes (mesh_2, mesh_3).
    // In Rocket League / RocketSim, Hoops nets are ball-only: cars pass through
    // them (chassis SAT and wheel suspension raycasts), while still colliding with
    // the rims (mesh_0, mesh_1), walls/corners (mesh_4..11), and plane quads (-1).
    const int cWidth = (int)HOOPS_GRID_DIMS.x;
    const int cCross = cWidth * (int)HOOPS_GRID_DIMS.y;
    const int cCells = cCross * (int)HOOPS_GRID_DIMS.z;
    std::vector<std::vector<int>> carCells(cCells);

    for (int i = 0; i < (int)g.tris.size(); i++)
    {
        if (g.nativeMesh[i] == 2 || g.nativeMesh[i] == 3) continue;
        const Int3 lo = g.cellLow[i];
        const Int3 hi = aabbToCell3D(
            g.aabbMax[i] + Vec3::fill(64.f), HOOPS_ARENA_MIN, HOOPS_GRID_DIMS, HOOPS_CELL_SIZE);

        for (int x = lo.x; x <= hi.x; x++)
        for (int y = lo.y; y <= hi.y; y++)
        for (int z = lo.z; z <= hi.z; z++)
        {
            carCells[cell3DToFlatIdx({ x, y, z }, cWidth, cCross)].push_back(i);
        }
    }

    g.prefix.assign(cCells + 1, 0);
    for (int c = 0; c < cCells; c++)
    {
        g.prefix[c + 1] = g.prefix[c] + (int)carCells[c].size();
    }

    g.carTriIdx.resize(g.prefix.back());
    for (int c = 0; c < cCells; c++)
    {
        std::copy(carCells[c].begin(), carCells[c].end(), g.carTriIdx.begin() + g.prefix[c]);
    }

    // Build a fine, ball-radius-padded broadphase grid dedicated to single-cell
    // ball-mesh queries (excludes synthetic nativeMesh < 0 plane quads).
    // Filter cells with exact sphere-to-AABB distance culling so rim/net cells
    // do not accumulate distant triangles from cube-padded bounding boxes.
    const float ballMarginVal =
        HOOPS_BALL_COLLISION_RADIUS + HOOPS_BALL_ARENA_CONTACT_BREAK + 1.f;
    const float ballMarginSq = ballMarginVal * ballMarginVal;
    const Vec3 ballMargin = Vec3::fill(ballMarginVal);
    const int bWidth = (int)HOOPS_BALL_GRID_DIMS.x;
    const int bCross = bWidth * (int)HOOPS_BALL_GRID_DIMS.y;
    const int bCells = bCross * (int)HOOPS_BALL_GRID_DIMS.z;
    std::vector<std::vector<int>> ballCells(bCells);

    for (int i = 0; i < (int)g.tris.size(); i++)
    {
        if (g.nativeMesh[i] < 0) continue;
        const Vec3 tMin = g.aabbMin[i];
        const Vec3 tMax = g.aabbMax[i];
        const Int3 lo = aabbToCell3D(
            tMin - ballMargin, HOOPS_ARENA_MIN, HOOPS_BALL_GRID_DIMS, HOOPS_BALL_CELL_SIZE);
        const Int3 hi = aabbToCell3D(
            tMax + ballMargin, HOOPS_ARENA_MIN, HOOPS_BALL_GRID_DIMS, HOOPS_BALL_CELL_SIZE);

        for (int x = lo.x; x <= hi.x; x++)
        {
            const float cMinX = HOOPS_ARENA_MIN.x + x * HOOPS_BALL_CELL_SIZE.x;
            const float cMaxX = cMinX + HOOPS_BALL_CELL_SIZE.x;
            const float dx = tMax.x < cMinX ? (cMinX - tMax.x) : (tMin.x > cMaxX ? (tMin.x - cMaxX) : 0.f);
            const float dx2 = dx * dx;
            if (dx2 > ballMarginSq) continue;

            for (int y = lo.y; y <= hi.y; y++)
            {
                const float cMinY = HOOPS_ARENA_MIN.y + y * HOOPS_BALL_CELL_SIZE.y;
                const float cMaxY = cMinY + HOOPS_BALL_CELL_SIZE.y;
                const float dy = tMax.y < cMinY ? (cMinY - tMax.y) : (tMin.y > cMaxY ? (tMin.y - cMaxY) : 0.f);
                const float dxy2 = dx2 + dy * dy;
                if (dxy2 > ballMarginSq) continue;

                for (int z = lo.z; z <= hi.z; z++)
                {
                    const float cMinZ = HOOPS_ARENA_MIN.z + z * HOOPS_BALL_CELL_SIZE.z;
                    const float cMaxZ = cMinZ + HOOPS_BALL_CELL_SIZE.z;
                    const float dz = tMax.z < cMinZ ? (cMinZ - tMax.z) : (tMin.z > cMaxZ ? (tMin.z - cMaxZ) : 0.f);
                    if (dxy2 + dz * dz > ballMarginSq) continue;

                    ballCells[cell3DToFlatIdx({ x, y, z }, bWidth, bCross)].push_back(i);
                }
            }
        }
    }

    const auto nativeOrderLess = [&](int a, int b)
    {
        return g.nativeMesh[a] * 10000 + g.nativeOrder[a]
             < g.nativeMesh[b] * 10000 + g.nativeOrder[b];
    };

    g.ballPrefix.assign(bCells + 1, 0);
    for (int c = 0; c < bCells; c++)
    {
        std::sort(ballCells[c].begin(), ballCells[c].end(), nativeOrderLess);
        g.ballPrefix[c + 1] = g.ballPrefix[c] + (int)ballCells[c].size();
    }

    g.ballTriIdx.resize(g.ballPrefix.back());
    for (int c = 0; c < bCells; c++)
    {
        std::copy(ballCells[c].begin(), ballCells[c].end(), g.ballTriIdx.begin() + g.ballPrefix[c]);
    }

    return g;
}
}  // namespace

ArenaMesh::ArenaMesh(GameMode mode)
    : gameMode(mode)
{
    if (mode == GAME_MODE_HOOPS)
    {
        static const HoopsHostGeometry g = buildHoopsGeometry();

        arenaMin = HOOPS_ARENA_MIN;
        gridDims = HOOPS_GRID_DIMS;
        cellSize = HOOPS_CELL_SIZE;
        gridWidth = (int)HOOPS_GRID_DIMS.x;
        gridCross = gridWidth * (int)HOOPS_GRID_DIMS.y;

        ballGridDims = HOOPS_BALL_GRID_DIMS;
        ballCellSize = HOOPS_BALL_CELL_SIZE;
        ballGridWidth = (int)HOOPS_BALL_GRID_DIMS.x;
        ballGridCross = ballGridWidth * (int)HOOPS_BALL_GRID_DIMS.y;

        numAnalyticPlanes = 6;
        for (int p = 0; p < 6; p++) planeNormals[p] = ARENA_PLANE_NORMALS_6[p];
        planeOffsets[0] = 0.f;
        planeOffsets[1] = -HOOPS_CEILING;
        planeOffsets[2] = -HOOPS_SIDE_WALL;
        planeOffsets[3] = -HOOPS_SIDE_WALL;
        planeOffsets[4] = -HOOPS_BACK_WALL;
        planeOffsets[5] = -HOOPS_BACK_WALL;

        ballRadius = HOOPS_BALL_COLLISION_RADIUS;
        ballArenaContactBreak = HOOPS_BALL_ARENA_CONTACT_BREAK;

        nTris  = (int)g.tris.size();
        nVerts = (int)g.verts.size();
        nCells = (int)HOOPS_GRID_DIMS.prod();

        verts = DeviceArray(g.verts);
        norms = DeviceArray(g.norms);
        tris  = DeviceArray(g.tris);

        aabbMin = DeviceArray(g.aabbMin);
        aabbMax = DeviceArray(g.aabbMax);
        cellLow = DeviceArray(g.cellLow);

        carTriIdx = DeviceArray(g.carTriIdx);
        ballTriIdx = DeviceArray(g.ballTriIdx);
        carPrefix = DeviceArray(g.prefix);
        ballPrefix = DeviceArray(g.ballPrefix);

        triAngs = DeviceArray(g.triAngs);
        nativeEdgeAngles = DeviceArray(g.nativeAngles);
        nativeEdgeFlags = DeviceArray(g.nativeFlags);
        nativeMesh = DeviceArray(g.nativeMesh);
        nativeOrder = DeviceArray(g.nativeOrder);
        nativeV0 = DeviceArray(g.nativeVerts[0]);
        nativeV1 = DeviceArray(g.nativeVerts[1]);
        nativeV2 = DeviceArray(g.nativeVerts[2]);
        hasNativeMetadata = true;
        return;
    }

    arenaMin = ARENA_MIN;
    gridDims = GRID_DIMS;
    cellSize = CELL_SIZE;
    gridWidth = (int)GRID_DIMS.x;
    gridCross = gridWidth * (int)GRID_DIMS.y;

    ballGridDims = GRID_DIMS;
    ballCellSize = CELL_SIZE;
    ballGridWidth = gridWidth;
    ballGridCross = gridCross;

    numAnalyticPlanes = 4;
    for (int p = 0; p < 4; p++) planeNormals[p] = ARENA_PLANE_NORMALS[p];
    planeOffsets[0] = 0.f;
    planeOffsets[1] = -2044.f;
    planeOffsets[2] = -SOCCAR_SIDE_WALL;
    planeOffsets[3] = -SOCCAR_SIDE_WALL;
    planeOffsets[4] = 0.f;
    planeOffsets[5] = 0.f;

    ballRadius = BALL_COLLISION_RADIUS;
    ballArenaContactBreak = BALL_ARENA_CONTACT_BREAK_SOCCAR;

    static const auto geometry  = parseObj();
    const auto& [hVerts, hTris] = geometry;

    static const auto hNorms = triNormals(hVerts, hTris);
    static const auto bounds = triBounds(hVerts, hTris);
    const auto& [hAabbMin, hAabbMax] = bounds;

    static const auto hCellLow = triCellLows(hAabbMin);
    static const auto grid = buildGrid(hCellLow, hAabbMax);
    const auto& [hTriIdx, hPrefix] = grid;

    static const auto hAngles = buildEdgeAngles(hVerts, hTris, hNorms);

    nTris  = (int)hTris.size();
    nVerts = (int)hVerts.size();
    nCells = (int)GRID_DIMS.prod();

    verts = DeviceArray(hVerts);
    norms = DeviceArray(hNorms);
    tris  = DeviceArray(hTris);

    aabbMin = DeviceArray(hAabbMin);
    aabbMax = DeviceArray(hAabbMax);
    cellLow = DeviceArray(hCellLow);

    carTriIdx = DeviceArray(hTriIdx);
    carPrefix = DeviceArray(hPrefix);

    triAngs = DeviceArray(hAngles);

    std::vector<Vec3> nativeAngles = hAngles;
    std::vector<int> flags(nTris);
    std::vector<int> mesh(nTris, 0);
    std::vector<int> order(nTris);
    std::vector<Vec3> nativeVerts[3];

    // Initialize native metadata from the existing arena geometry
    for (int j = 0; j < 3; j++)
    {
        nativeVerts[j].resize(nTris);

        for (int i = 0; i < nTris; i++)
        {
            nativeVerts[j][i] = hVerts[triangleVertex(hTris[i], j)] * .02f;
        }
    }

    for (int i = 0; i < nTris; i++)
    {
        order[i] = i;
    }

    // Override the defaults when native mesh metadata is available
    if (const char* path = std::getenv("CARL_ARENA_METADATA"))
    {
        std::ifstream file(path);
        int count = 0;
        file >> count;

        if (count != nTris)
        {
            throw std::runtime_error("CARL arena metadata triangle count mismatch");
        }

        for (int i = 0; i < nTris; i++)
        {
            auto& angles = nativeAngles[i];
            file >> mesh[i] >> order[i] >> angles.x >> angles.y >> angles.z >> flags[i];

            for (int j = 0; j < 3; j++)
            {
                auto& vertex = nativeVerts[j][i];
                file >> vertex.x >> vertex.y >> vertex.z;
            }
        }

        if (!file)
        {
            throw std::runtime_error("Invalid CARL arena metadata");
        }

        hasNativeMetadata = true;
    }

    nativeEdgeAngles = DeviceArray(nativeAngles);
    nativeEdgeFlags = DeviceArray(flags);
    nativeMesh = DeviceArray(mesh);
    nativeOrder = DeviceArray(order);
    nativeV0 = DeviceArray(nativeVerts[0]);
    nativeV1 = DeviceArray(nativeVerts[1]);
    nativeV2 = DeviceArray(nativeVerts[2]);

    // Expand triangle bounds by the ball contact radius so a ball queries one cell.
    constexpr float ballGridMargin = BALL_COLLISION_RADIUS + 2.f;
    static const auto ballGrid = buildBallGrid(hAabbMin, hAabbMax, ballGridMargin);
    const auto& [hBallTriIdx, hBallPrefix] = ballGrid;

    // Order ball triangles by native mesh and traversal position within each cell
    std::vector<int> ballIndices = hBallTriIdx;
    const auto nativeOrderLess = [&](int a, int b)
    {
        return mesh[a] * 10000 + order[a] < mesh[b] * 10000 + order[b];
    };

    for (int cell = 0; cell < nCells; cell++)
    {
        std::sort(
            ballIndices.begin() + hBallPrefix[cell],
            ballIndices.begin() + hBallPrefix[cell + 1],
            nativeOrderLess);
    }

    ballTriIdx = DeviceArray(ballIndices);
    ballPrefix = DeviceArray(hBallPrefix);
}
