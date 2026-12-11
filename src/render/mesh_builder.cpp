#include "render/mesh_builder.hpp"

#include <array>
#include <cmath>
#include <map>
#include <utility>

#include <glm/gtc/matrix_transform.hpp>

namespace relsim::render {

namespace {

constexpr float kPi    = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;

void appendBox(ProceduralMeshData& m, const glm::mat4& xform, const glm::vec3& half_ext) {
    const uint32_t base = static_cast<uint32_t>(m.vertices.size());
    const float hx = half_ext.x, hy = half_ext.y, hz = half_ext.z;
    const std::array<glm::vec3, 8> pts = {{
        {-hx, -hy, -hz}, { hx, -hy, -hz}, { hx,  hy, -hz}, {-hx,  hy, -hz},
        {-hx, -hy,  hz}, { hx, -hy,  hz}, { hx,  hy,  hz}, {-hx,  hy,  hz},
    }};
    for (const auto& p : pts) {
        m.vertices.push_back(glm::vec3(xform * glm::vec4(p, 1.0f)));
    }
    const std::array<uint32_t, 36> idx = {
        4, 5, 6,  4, 6, 7,
        1, 0, 3,  1, 3, 2,
        5, 1, 2,  5, 2, 6,
        0, 4, 7,  0, 7, 3,
        7, 6, 2,  7, 2, 3,
        0, 1, 5,  0, 5, 4,
    };
    for (uint32_t i : idx) m.indices.push_back(base + i);
}

// Append a tapered prism (lofts from rear rectangle at z0 to front rectangle at z1)
void appendTaperedPrism(ProceduralMeshData& m,
                        float z0, float w0, float h0_bot, float h0_top,
                        float z1, float w1, float h1_bot, float h1_top,
                        const glm::mat4& xform = glm::mat4(1.0f)) {
    const uint32_t base = static_cast<uint32_t>(m.vertices.size());
    const std::array<glm::vec3, 8> pts = {{
        {-w1, h1_bot, z1}, { w1, h1_bot, z1}, { w1, h1_top, z1}, {-w1, h1_top, z1},
        {-w0, h0_bot, z0}, { w0, h0_bot, z0}, { w0, h0_top, z0}, {-w0, h0_top, z0},
    }};
    for (const auto& p : pts) {
        m.vertices.push_back(glm::vec3(xform * glm::vec4(p, 1.0f)));
    }
    const std::array<uint32_t, 36> idx = {
        4, 5, 6,  4, 6, 7,
        1, 0, 3,  1, 3, 2,
        5, 1, 2,  5, 2, 6,
        0, 4, 7,  0, 7, 3,
        7, 6, 2,  7, 2, 3,
        0, 1, 5,  0, 5, 4,
    };
    for (uint32_t i : idx) m.indices.push_back(base + i);
}

// Append an N-sided capped cylinder/prism along Z from z0 to z1
void appendCylinderZ(ProceduralMeshData& m, int sides, float r0, float r1, float z0, float z1,
                     const glm::mat4& xform = glm::mat4(1.0f)) {
    const uint32_t base = static_cast<uint32_t>(m.vertices.size());
    for (int i = 0; i < sides; ++i) {
        const float a = static_cast<float>(i) * (kTwoPi / static_cast<float>(sides));
        const float ca = std::cos(a), sa = std::sin(a);
        m.vertices.push_back(glm::vec3(xform * glm::vec4(ca * r0, sa * r0, z0, 1.0f)));
        m.vertices.push_back(glm::vec3(xform * glm::vec4(ca * r1, sa * r1, z1, 1.0f)));
    }
    const uint32_t c0 = static_cast<uint32_t>(m.vertices.size());
    m.vertices.push_back(glm::vec3(xform * glm::vec4(0.0f, 0.0f, z0, 1.0f)));
    const uint32_t c1 = static_cast<uint32_t>(m.vertices.size());
    m.vertices.push_back(glm::vec3(xform * glm::vec4(0.0f, 0.0f, z1, 1.0f)));

    for (int i = 0; i < sides; ++i) {
        const int ni = (i + 1) % sides;
        const uint32_t a0 = base + static_cast<uint32_t>(i * 2);
        const uint32_t a1 = base + static_cast<uint32_t>(i * 2 + 1);
        const uint32_t b0 = base + static_cast<uint32_t>(ni * 2);
        const uint32_t b1 = base + static_cast<uint32_t>(ni * 2 + 1);
        m.indices.push_back(a0); m.indices.push_back(b0); m.indices.push_back(b1);
        m.indices.push_back(a0); m.indices.push_back(b1); m.indices.push_back(a1);
        // Caps
        m.indices.push_back(c0); m.indices.push_back(b0); m.indices.push_back(a0);
        m.indices.push_back(c1); m.indices.push_back(a1); m.indices.push_back(b1);
    }
}

float hash3(const glm::vec3& p, uint32_t seed) {
    const float h = std::sin(glm::dot(p, glm::vec3(127.1f, 311.7f, 74.7f)) + static_cast<float>(seed) * 19.31f) * 43758.5453f;
    return h - std::floor(h);
}

} // namespace

// ============================================================================
// 1. Elite-Inspired Swept Delta-Wedge Starship (Nose toward -Z, Engines at +Z)
// ============================================================================
ProceduralMeshData generateStarshipMesh() {
    ProceduralMeshData m{};

    // Loft the pressure hull through elliptical frames, from the survey nose to the engine deck.
    struct Frame { float z, width, height, centerY; };
    auto loft = [&](std::initializer_list<Frame> frames, float offsetX, float sweep) {
        constexpr int sides = 12;
        uint32_t base = static_cast<uint32_t>(m.vertices.size());
        uint32_t ring = 0;
        for (const auto& f : frames) {
            for (int j = 0; j < sides; ++j) {
                float angle = kTwoPi * j / sides;
                m.vertices.emplace_back(offsetX + sweep*f.z + f.width*std::cos(angle),
                                        f.centerY + f.height*std::sin(angle), f.z);
            }
            if (ring > 0) for (uint32_t j = 0; j < sides; ++j) {
                uint32_t i = base + (ring-1)*sides, k = (j+1)%sides;
                m.indices.insert(m.indices.end(), {i+j,i+k,i+j+sides, i+k,i+k+sides,i+j+sides});
            }
            ++ring;
        }
        for (uint32_t j = 1; j + 1 < sides; ++j) {
            m.indices.insert(m.indices.end(), {base,base+j+1,base+j});
            uint32_t end = base + (ring-1)*sides;
            m.indices.insert(m.indices.end(), {end,end+j,end+j+1});
        }
    };
    loft({{-1.12f,.048f,.035f,-.018f},{-.76f,.19f,.105f,.0f},{-.32f,.30f,.14f,.025f},
          {.18f,.38f,.18f,.025f},{.47f,.36f,.16f,.0f},{.68f,.25f,.10f,-.025f}},0,0);
    loft({{-.68f,.04f,.02f,.085f},{-.47f,.14f,.105f,.13f},{-.18f,.19f,.14f,.14f},
          {.06f,.175f,.09f,.145f},{.23f,.11f,.035f,.15f}},0,0);
    for (float side : {-1.0f, 1.0f}) {
        // Swept lifting surfaces with narrow leading edges and faceted twin engine nacelles.
        glm::mat4 wing = glm::translate(glm::mat4(1), glm::vec3(side*.59f,-.024f,.075f));
        wing = glm::rotate(wing,side*.52f,glm::vec3(0,1,0));
        appendTaperedPrism(m,.44f,.49f,-.043f,.047f, -.36f,.085f,-.016f,.017f,wing);
        loft({{-.56f,.028f,.036f,-.045f},{-.28f,.11f,.115f,-.02f},{.22f,.165f,.16f,-.016f},
              {.58f,.18f,.155f,-.01f},{.77f,.14f,.128f,0}},side*.53f,0);
        glm::mat4 nozzle = glm::translate(glm::mat4(1),glm::vec3(side*.53f,0,0));
        appendCylinderZ(m,12,.13f,.107f,.74f,.82f,nozzle);
        glm::mat4 fin = glm::translate(glm::mat4(1),glm::vec3(side*.62f,.1f,.46f));
        fin = glm::rotate(fin,-side*.55f,glm::vec3(0,0,1));
        appendTaperedPrism(m,.25f,.024f,-.03f,.28f, -.18f,.034f,-.04f,.01f,fin);
    }
    return m;
}

// ============================================================================
// 2. Iconic Elite-Style Beveled Coriolis Mega-Station (w/ Docking Slot & Trusses)
// ============================================================================
ProceduralMeshData generateCoriolisStationMesh() {
    ProceduralMeshData m{};

    // Core beveled octagonal Coriolis body (central drum + front/rear tapered frustums)
    appendCylinderZ(m, 8, 0.92f, 0.92f, -0.42f,  0.42f);
    appendCylinderZ(m, 8, 0.92f, 0.58f,  0.42f,  0.86f);
    appendCylinderZ(m, 8, 0.58f, 0.92f, -0.86f, -0.42f);

    // Armored docking port collar (front -Z "mail-slot" frame)
    appendBox(m, glm::translate(glm::mat4(1.0f), glm::vec3(0.0f,  0.14f, -0.92f)), glm::vec3(0.32f, 0.045f, 0.10f));
    appendBox(m, glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, -0.14f, -0.92f)), glm::vec3(0.32f, 0.045f, 0.10f));
    appendBox(m, glm::translate(glm::mat4(1.0f), glm::vec3(-0.30f, 0.0f, -0.92f)), glm::vec3(0.045f, 0.16f, 0.10f));
    appendBox(m, glm::translate(glm::mat4(1.0f), glm::vec3( 0.30f, 0.0f, -0.92f)), glm::vec3(0.045f, 0.16f, 0.10f));

    // 4 Radial Habitat / Solar Truss Arms + outer counterweight rings
    for (int i = 0; i < 4; ++i) {
        const float ang = static_cast<float>(i) * (kPi * 0.5f) + 0.3927f;
        glm::mat4 rot = glm::rotate(glm::mat4(1.0f), ang, glm::vec3(0.0f, 0.0f, 1.0f));
        appendBox(m, rot * glm::translate(glm::mat4(1.0f), glm::vec3(1.22f, 0.0f, 0.0f)),
                  glm::vec3(0.45f, 0.07f, 0.11f));
        // Outer solar collector panel / habitat pod
        appendBox(m, rot * glm::translate(glm::mat4(1.0f), glm::vec3(1.68f, 0.0f, 0.0f)),
                  glm::vec3(0.14f, 0.38f, 0.24f));
    }

    // Rear reactor spire & comms mast (+Z)
    appendCylinderZ(m, 6, 0.18f, 0.06f, 0.86f, 1.48f);
    return m;
}

// ============================================================================
// 3. Sculpted Continuous Beveled Titanium Orbital Jump Gate Super-Ring
// ============================================================================
ProceduralMeshData generateJumpGateRingMesh() {
    ProceduralMeshData m{};
    constexpr int kSegs = 24;
    const float R = 1.0f; // Normalized radius = 1.0 (scaled by instance transform!)

    for (int i = 0; i < kSegs; ++i) {
        const float a0 = static_cast<float>(i) * (kTwoPi / static_cast<float>(kSegs));
        const float a1 = static_cast<float>(i + 1) * (kTwoPi / static_cast<float>(kSegs));
        const float am = 0.5f * (a0 + a1);
        const float chord = 2.0f * R * std::sin(kPi / static_cast<float>(kSegs));

        glm::mat4 seg = glm::rotate(glm::mat4(1.0f), am, glm::vec3(0.0f, 0.0f, 1.0f));
        seg = glm::translate(seg, glm::vec3(R, 0.0f, 0.0f));

        // Main structural beveled ring hull
        appendBox(m, seg, glm::vec3(0.085f, chord * 0.54f, 0.11f));
        // Outer cooling fin flange
        appendBox(m, seg * glm::translate(glm::mat4(1.0f), glm::vec3(0.095f, 0.0f, 0.0f)),
                  glm::vec3(0.045f, chord * 0.36f, 0.055f));

        // 4 Heavy Radial Stabilizer Pylons & Warp Coils every 6 segments
        if ((i % 6) == 0) {
            appendBox(m, seg * glm::translate(glm::mat4(1.0f), glm::vec3(0.24f, 0.0f, 0.0f)),
                      glm::vec3(0.18f, 0.075f, 0.18f));
            // Inner glowing warp-field emitter prong pointing inward
            appendBox(m, seg * glm::translate(glm::mat4(1.0f), glm::vec3(-0.13f, 0.0f, 0.0f)),
                      glm::vec3(0.08f, 0.045f, 0.06f));
        }
    }
    return m;
}

// ============================================================================
// 4. Craggy Displaced 2-Subdivision Icosphere Rocky Asteroid (~320 tris)
// ============================================================================
ProceduralMeshData generateAsteroidMesh(uint32_t seed) {
    const float t = (1.0f + std::sqrt(5.0f)) * 0.5f;
    std::vector<glm::vec3> verts = {
        {-1,  t,  0}, { 1,  t,  0}, {-1, -t,  0}, { 1, -t,  0},
        { 0, -1,  t}, { 0,  1,  t}, { 0, -1, -t}, { 0,  1, -t},
        { t,  0, -1}, { t,  0,  1}, {-t,  0, -1}, {-t,  0,  1},
    };
    for (auto& v : verts) v = glm::normalize(v);

    std::vector<uint32_t> tris = {
        0,11,5,  0,5,1,   0,1,7,   0,7,10,  0,10,11,
        1,5,9,   5,11,4,  11,10,2, 10,7,6,  7,1,8,
        3,9,4,   3,4,2,   3,2,6,   3,6,8,   3,8,9,
        4,9,5,   2,4,11,  6,2,10,  8,6,7,   9,8,1,
    };

    // 2 subdivisions -> 320 crisp rocky facets
    for (int sub = 0; sub < 2; ++sub) {
        std::map<std::pair<uint32_t, uint32_t>, uint32_t> mid_cache;
        auto getMid = [&](uint32_t a, uint32_t b) -> uint32_t {
            const auto key = std::make_pair(std::min(a, b), std::max(a, b));
            auto it = mid_cache.find(key);
            if (it != mid_cache.end()) return it->second;
            const uint32_t idx = static_cast<uint32_t>(verts.size());
            verts.push_back(glm::normalize(0.5f * (verts[a] + verts[b])));
            mid_cache[key] = idx;
            return idx;
        };
        std::vector<uint32_t> next_tris;
        next_tris.reserve(tris.size() * 4);
        for (size_t i = 0; i < tris.size(); i += 3) {
            const uint32_t a = tris[i], b = tris[i + 1], c = tris[i + 2];
            const uint32_t ab = getMid(a, b);
            const uint32_t bc = getMid(b, c);
            const uint32_t ca = getMid(c, a);
            next_tris.insert(next_tris.end(), {a, ab, ca,  b, bc, ab,  c, ca, bc,  ab, bc, ca});
        }
        tris = std::move(next_tris);
    }

    // Craggy multi-harmonic asteroid rock displacement + non-uniform triaxial stretch
    const float sx = 0.85f + 0.35f * hash3({1.0f, 0.0f, 0.0f}, seed);
    const float sy = 0.72f + 0.32f * hash3({0.0f, 1.0f, 0.0f}, seed);
    const float sz = 0.88f + 0.38f * hash3({0.0f, 0.0f, 1.0f}, seed);

    for (auto& v : verts) {
        const float n1 = std::sin(v.x * 3.1f + static_cast<float>(seed)) * std::cos(v.y * 2.7f - static_cast<float>(seed) * 0.5f);
        const float n2 = std::sin(v.z * 5.3f + v.x * 4.1f + static_cast<float>(seed) * 2.1f);
        const float cr = hash3(glm::floor(v * 3.5f), seed) - 0.5f;
        const float disp = 0.82f + 0.16f * n1 + 0.08f * n2 + 0.10f * cr;
        v = glm::vec3(v.x * sx, v.y * sy, v.z * sz) * disp;
    }

    return {std::move(verts), std::move(tris)};
}

} // namespace relsim::render
