#pragma once

#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../Cuda/Math.cuh"

inline std::ifstream openArenaMeshObjFile(
    const char* envVar,
    const char* assetName)
{
    const char* configuredPath = std::getenv(envVar);
    const std::string sourceFile = __FILE__;
    const std::string sourceMarker = "/include/";
    const size_t markerPos = sourceFile.rfind(sourceMarker);

    const std::string sourceTreePath = markerPos == std::string::npos
        ? std::string{}
        : sourceFile.substr(0, markerPos) + "/assets/" + assetName;

    const std::string candidates[] = {
        configuredPath ? configuredPath : "",
        std::string("assets/") + assetName,
        std::string("../assets/") + assetName,
        sourceTreePath,
    };

    for (const std::string& candidate : candidates)
    {
        if (candidate.empty()) continue;

        std::ifstream file(candidate);
        if (file.is_open())
        {
            return file;
        }
    }

    throw std::runtime_error(std::string("failed to open assets/") + assetName);
}

inline std::ifstream openArenaMeshObj()
{
    return openArenaMeshObjFile("CARL_ARENA_OBJ", "arena.obj");
}

inline void weldExactVertices(
    std::vector<Vec3>& verts,
    std::vector<Int3>& tris)
{
    std::vector<Vec3> welded;
    std::vector<int> remap(verts.size());
    std::map<std::array<uint32_t, 3>, int> vertexIds;

    welded.reserve(verts.size());

    for (size_t i = 0; i < verts.size(); i++)
    {
        const Vec3& v = verts[i];

        const auto bits = [](float value)
        {
            return std::bit_cast<uint32_t>(value == 0.f ? 0.f : value);
        };
        
        const std::array key = { bits(v.x), bits(v.y), bits(v.z) };
        const int nextId = (int)welded.size();
        const auto [entry, inserted] = vertexIds.emplace(key, nextId);

        if (inserted) welded.push_back(v);
        remap[i] = entry->second;
    }

    for (Int3& tri : tris)
    {
        if (tri.x < 0 || tri.x >= (int)remap.size() ||
            tri.y < 0 || tri.y >= (int)remap.size() ||
            tri.z < 0 || tri.z >= (int)remap.size())
        {
            throw std::runtime_error("OBJ triangle index is out of range");
        }

        tri = { remap[tri.x], remap[tri.y], remap[tri.z] };
    }

    verts = std::move(welded);
}

inline std::pair<std::vector<Vec3>, std::vector<Int3>> parseObj()
{
    std::vector<Vec3> verts;
    std::vector<Int3> tris;

    std::string line;
    std::ifstream file = openArenaMeshObj();

    while (std::getline(file, line))
    {
        std::string type;
        std::istringstream s(line);
        if (!(s >> type)) continue;

        if (type == "v")
        {
            // The source .obj uses a swapped X/Y axis convention
            float x, y, z;
            if (!(s >> y >> x >> z))
                throw std::runtime_error("invalid OBJ vertex");
            verts.push_back({ x, y, z });
        }
        else if (type == "f")
        {
            // .obj face indices are 1-based
            int x, y, z;
            if (!(s >> x >> y >> z))
                throw std::runtime_error("invalid OBJ triangle");
            tris.push_back({ x - 1, y - 1, z - 1 });
        }
    }

    weldExactVertices(verts, tris);

    return { std::move(verts), std::move(tris) };
}

struct ObjMeshGroup
{
    int meshId;
    std::vector<Vec3> verts;
    std::vector<Int3> tris;
};

inline std::vector<ObjMeshGroup> parseGroupedObj(
    const char* envVar,
    const char* assetName)
{
    std::vector<Vec3> allVerts;
    std::vector<std::pair<int, std::vector<Int3>>> rawGroups;

    std::string line;
    std::ifstream file = openArenaMeshObjFile(envVar, assetName);

    int currentMesh = 0;
    int nextAutoMesh = 0;

    auto ensureGroup = [&](int meshId) -> std::vector<Int3>&
    {
        if (rawGroups.empty() || rawGroups.back().first != meshId)
        {
            rawGroups.push_back({ meshId, {} });
        }
        return rawGroups.back().second;
    };

    while (std::getline(file, line))
    {
        std::string type;
        std::istringstream s(line);
        if (!(s >> type)) continue;

        if (type == "o" || type == "g")
        {
            std::string name;
            if (!(s >> name)) continue;
            if (name == "plane" || name.rfind("plane", 0) == 0)
            {
                currentMesh = -1;
            }
            else if (name.rfind("mesh_", 0) == 0)
            {
                currentMesh = std::stoi(name.substr(5));
            }
            else
            {
                currentMesh = nextAutoMesh++;
            }
        }
        else if (type == "v")
        {
            float x, y, z;
            if (!(s >> y >> x >> z))
                throw std::runtime_error("invalid OBJ vertex");
            allVerts.push_back({ x, y, z });
        }
        else if (type == "f")
        {
            int x, y, z;
            if (!(s >> x >> y >> z))
                throw std::runtime_error("invalid OBJ triangle");
            ensureGroup(currentMesh).push_back({ x - 1, y - 1, z - 1 });
        }
    }

    std::vector<ObjMeshGroup> groups;
    groups.reserve(rawGroups.size());

    for (auto& [meshId, groupTris] : rawGroups)
    {
        if (groupTris.empty()) continue;

        // Compact global vertices into a local vertex buffer per mesh before welding
        std::vector<Vec3> localVerts;
        std::vector<Int3> localTris;
        localTris.reserve(groupTris.size());
        std::map<int, int> globalToLocal;

        auto mapVert = [&](int gIdx) -> int
        {
            if (gIdx < 0 || gIdx >= (int)allVerts.size())
                throw std::runtime_error("OBJ triangle index is out of range");
            auto [it, inserted] = globalToLocal.emplace(gIdx, (int)localVerts.size());
            if (inserted) localVerts.push_back(allVerts[gIdx]);
            return it->second;
        };

        for (const Int3& tri : groupTris)
        {
            localTris.push_back({ mapVert(tri.x), mapVert(tri.y), mapVert(tri.z) });
        }

        weldExactVertices(localVerts, localTris);
        groups.push_back({ meshId, std::move(localVerts), std::move(localTris) });
    }

    return groups;
}
