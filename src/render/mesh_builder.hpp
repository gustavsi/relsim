#pragma once

#include <cstdint>
#include <vector>

#include <glm/glm.hpp>

namespace relsim::render {

struct ProceduralMeshData {
    std::vector<glm::vec3> vertices;
    std::vector<uint32_t>  indices;
};

// Detailed multi-part 3D sci-fi meshes accelerated directly on RDNA 4 BVH8 RT hardware
ProceduralMeshData generateStarshipMesh();             // Elite-inspired swept delta-wedge starship (nacelles, canopy, wings)
ProceduralMeshData generateCoriolisStationMesh();      // Octagonal cuboctahedron Coriolis station w/ docking bay & solar trusses
ProceduralMeshData generateJumpGateRingMesh();         // Sculpted beveled titanium jump gate mega-ring w/ inner coil ribs
ProceduralMeshData generateAsteroidMesh(uint32_t seed);// Craggy 2-subdiv displaced rocky asteroid

} // namespace relsim::render
