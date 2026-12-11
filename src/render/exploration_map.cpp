#include "render/exploration_map.hpp"

#if RELSIM_HAS_SDL3
#include <imgui.h>
#include <cstdio>

namespace relsim::render {
namespace {

using namespace explore;

struct ChartPoint {
    int index;
    const std::string& name;
    glm::dvec3 position;
    bool here;
    bool selected;
    bool surveyed;
};

std::string distanceText(double km) {
    char s[48];
    const double ly = km / (physics::kLightYearM * 0.001);
    if (ly > 1000000)
        std::snprintf(s, sizeof(s), "%.3f Mly", ly / 1e6);
    else if (ly >= 0.1)
        std::snprintf(s, sizeof(s), "%.2f ly", ly);
    else if (km >= 0.05 * kmPerAu)
        std::snprintf(s, sizeof(s), "%.3f AU", km / kmPerAu);
    else if (std::abs(km) < 1.0)
        std::snprintf(s, sizeof(s), "%.0f m", km * 1000.0);
    else
        std::snprintf(s, sizeof(s), "%.2f km", km);
    return s;
}

int plot(const std::vector<ChartPoint>& points, int level, glm::dvec3 center, double unit) {
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const ImVec2 size(std::max(80.f, ImGui::GetContentRegionAvail().x),
                      std::max(100.f, ImGui::GetContentRegionAvail().y));
    ImGui::InvisibleButton("Chart", size);
    auto* dl = ImGui::GetWindowDrawList();
    const ImVec2 end(origin.x + size.x, origin.y + size.y);
    const ImVec2 mid((origin.x + end.x) * 0.5f, (origin.y + end.y) * 0.5f);
    dl->PushClipRect(origin, end, true);
    dl->AddRectFilled(origin, end, IM_COL32(8, 17, 25, 255), 5);
    const float span = std::min(size.x, size.y) * 0.4f;
    for (int i = 1; i <= 4; ++i)
        dl->AddCircle(mid, span * i / 4.f, IM_COL32(48, 76, 88, 126), 96);
    dl->AddLine({origin.x, mid.y}, {end.x, mid.y}, IM_COL32(48, 76, 88, 110));
    dl->AddLine({mid.x, origin.y}, {mid.x, end.y}, IM_COL32(48, 76, 88, 110));

    double maxR = 1;
    double xSpan = 1, zSpan = 1;
    for (const auto& p : points) {
        const auto relative = p.position - center;
        xSpan = std::max(xSpan, std::abs(relative.x));
        zSpan = std::max(zSpan, std::abs(relative.z));
        const double r = glm::length(relative) / unit;
        maxR = std::max(maxR, level == 0 ? r : std::log1p(r));
    }
    ImVec2 mouse = ImGui::GetIO().MousePos;
    int nearest = -1;
    float best = 14;
    std::vector<std::pair<ImVec2, ImVec2>> labels;
    // Reserve labels for the selected target and ship before annotating neighboring objects.
    std::vector<const ChartPoint*> ordered;
    for (const auto& point : points)
        ordered.push_back(&point);
    std::stable_sort(ordered.begin(), ordered.end(), [](const ChartPoint* a, const ChartPoint* b) {
        return (int(a->selected) * 2 + int(a->here)) > (int(b->selected) * 2 + int(b->here));
    });
    for (const auto* point : ordered) {
        const auto& p = *point;
        auto v = p.position - center;
        const double r = glm::length(v);
        const double scale = level == 0 ? std::min(size.x * 0.43 / xSpan, size.y * 0.37 / zSpan)
                             : r == 0   ? 0
                                        : std::log1p(r / unit) * span / (r * maxR);
        ImVec2 pos(mid.x + float(scale * v.x), mid.y + float(scale * v.z));
        const auto color = p.selected ? IM_COL32(255, 192, 104, 255)
                           : p.here   ? IM_COL32(111, 236, 192, 255)
                                      : IM_COL32(137, 199, 235, 255);
        if (p.selected || p.here) dl->AddCircle(pos, 9, color, 28, 1.2f);
        dl->AddCircleFilled(pos, p.surveyed ? 4.f : 3.f, color, 16);
        if (level == 0) {
            for (int arm = 0; arm < 2; ++arm) {
                for (int j = 0; j <= 22; ++j) {
                    float t = j / 22.f, a = t * 5.4f + arm * 3.14159f + p.index;
                    dl->PathLineTo({pos.x + t * 19 * std::cos(a), pos.y + t * 8 * std::sin(a)});
                }
                dl->PathStroke(color, 0, 1.f);
            }
        }
        {
            const float labelWidth = ImGui::CalcTextSize(p.name.c_str()).x;
            float gap = level == 0 ? 22 : 12;
            float lx = pos.x + gap + labelWidth > end.x ? pos.x - labelWidth - gap : pos.x + gap;
            ImVec2 lo(lx, pos.y - 8), hi(lx + labelWidth + 5, pos.y + 10);
            bool overlaps = std::any_of(labels.begin(), labels.end(), [&](const auto& bounds) {
                return lo.x < bounds.second.x && hi.x > bounds.first.x && lo.y < bounds.second.y &&
                       hi.y > bounds.first.y;
            });
            if (!overlaps) {
                dl->AddText(lo, color, p.name.c_str());
                labels.emplace_back(lo, hi);
            }
        }
        float distance = std::hypot(mouse.x - pos.x, mouse.y - pos.y);
        if (p.index >= 0 && distance < best) {
            best = distance;
            nearest = p.index;
        }
    }
    dl->AddText({origin.x + 10, end.y - 25}, IM_COL32(106, 148, 166, 255),
                level == 0 ? "X / Z     LINEAR" : "X / Z     LOG RADIUS");
    dl->PopClipRect();
    if (nearest >= 0 && ImGui::IsItemHovered()) {
        for (const auto& p : points)
            if (p.index == nearest) ImGui::SetTooltip("%s", p.name.c_str());
        if (ImGui::IsMouseClicked(0)) return nearest;
    }
    return -1;
}

void drawFlightStrip(const Atlas& atlas, const Position& ship, Navigation& nav, float spaceVisibility) {
    const auto& sys = atlas.systems[ship.system];
    ImGui::SetNextWindowPos({14, ImGui::GetIO().DisplaySize.y - 14}, ImGuiCond_Always, {0, 1});
    ImGui::SetNextWindowBgAlpha(0.84f);
    ImGui::Begin("##flight-atlas", nullptr,
                 ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoSavedSettings |
                     ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoNav |
                     ImGuiWindowFlags_NoFocusOnAppearing);
    ImGui::TextColored({0.55f, 0.86f, 0.98f, 1}, "%s  /  %s", atlas.galaxies[sys.galaxy].name.c_str(),
                       sys.name.c_str());
    if (nav.charging) {
        const float t = float(std::min(1.0, nav.charging->elapsed / chargeSeconds));
        const auto& route = *nav.charging;
        const auto display = ImGui::GetIO().DisplaySize;
        ImVec2 center(display.x * 0.5f, display.y * 0.5f);
        auto* dl = ImGui::GetBackgroundDrawList();
        for (int i = 0; spaceVisibility > 0 && i < 80; ++i) {
            const float angle = i * 2.399963f;
            float phase = std::fmod(i * 0.618034f + float(std::fmod(route.elapsed * 0.85, 1.0)), 1.f);
            float r = display.y * (0.1f + phase * phase);
            float length = display.y * 0.16f * t * t * phase;
            const ImVec2 d(std::cos(angle), std::sin(angle));
            dl->AddLine({center.x + d.x * r, center.y + d.y * r},
                        {center.x + d.x * (r + length), center.y + d.y * (r + length)},
                        IM_COL32(145, 205, 248, int(170 * t * phase * spaceVisibility)), 1.2f);
        }
        ImGui::Text("%s  /  %s", route.duration > 0 ? "WARP" : "CHARGING", atlas.at(route.target).name.c_str());
        if (route.duration > 0) {
            double eta = std::max(0.0, route.duration + chargeSeconds - route.elapsed);
            ImGui::Text("%s left   %.0f s   %dx", distanceText(route.distanceKm * (1 - route.progress)).c_str(),
                        eta, route.timeScale);
        }
        ImGui::ProgressBar(route.duration > 0 ? float(route.progress) : t, {220, 5}, "");
        if (ImGui::SmallButton("Cancel warp [J]")) nav.cancel();
    } else {
        if (nav.messageSeconds > 0) ImGui::TextUnformatted(nav.message.c_str());
        for (const auto& b : sys.bodies) {
            if (!hasSurface(b.kind)) continue;
            auto outward = ship.km - b.km;
            double altitude = glm::length(outward) - surfaceRadius(b, glm::normalize(outward));
            if (altitude < b.radius * 2) {
                ImGui::Text("%s   ALT  %s", b.name.c_str(), distanceText(altitude).c_str());
                const char* gear = nav.landing.gear == Gear::Landed ? "Landed / take off [Y / L]" :
                                   nav.landing.gear == Gear::Descending ? "Gear down / descending" :
                                   nav.landing.gear == Gear::Ascending ? "Lifting off" : "Deploy gear [Y / L]";
                if (altitude <= 15 && ImGui::SmallButton(gear)) nav.toggleLanding(atlas, ship);
                break;
            }
        }
        if (ImGui::SmallButton("Atlas [G]")) nav.mapOpen = true;
        ImGui::SameLine();
        if (ImGui::SmallButton("Survey [F]")) nav.scanRequested = true;
    }
    ImGui::End();
}
} // namespace

void ExplorationMap::locate(const explore::Atlas& atlas, const explore::Position& ship) {
    system_ = ship.system;
    galaxy_ = atlas.systems[system_].galaxy;
    level_ = 2;
}

void ExplorationMap::input(MapInput key, const explore::Atlas& atlas, explore::Navigation& nav) {
    using namespace explore;
    auto selectSystem = [&](int index) {
        system_ = index;
        galaxy_ = atlas.systems[index].galaxy;
        nav.selected = {index, atlas.systems[index].primary};
        nav.approach = Approach::StandOff;
    };
    if (key == MapInput::Back) {
        if (level_ > 0) --level_; else nav.mapOpen = false;
    } else if (key == MapInput::Open && level_ < 2) {
        ++level_;
    } else if (key == MapInput::Warp || key == MapInput::Open) {
        if (nav.charging) nav.cancel(); else nav.engage();
    } else if (key == MapInput::Approach && hasSurface(atlas.at(nav.selected).kind)) {
        nav.approach = nav.approach == Approach::LowPass ? Approach::StandOff : Approach::LowPass;
    } else if (key == MapInput::TimeScale) {
        nav.warpTimeScale = nav.warpTimeScale == 1 ? 1000 : nav.warpTimeScale == 1000 ? 100000 : 1;
    } else if (key == MapInput::Next || key == MapInput::Previous) {
        const int step = key == MapInput::Next ? 1 : -1;
        auto next = [step](int i, int n) { return (i + step + n) % n; };
        if (level_ == 0) {
            galaxy_ = next(galaxy_, int(atlas.galaxies.size()));
            for (int i = 0; i < int(atlas.systems.size()); ++i)
                if (atlas.systems[i].galaxy == galaxy_) { selectSystem(i); break; }
        } else if (level_ == 1) {
            int i = system_;
            do { i = next(i, int(atlas.systems.size())); } while (atlas.systems[i].galaxy != galaxy_);
            selectSystem(i);
        } else {
            int i = nav.selected.system == system_ ? nav.selected.body : atlas.systems[system_].primary;
            nav.selected = {system_, next(i, int(atlas.systems[system_].bodies.size()))};
            if (!hasSurface(atlas.at(nav.selected).kind)) nav.approach = Approach::StandOff;
        }
    }
}

void ExplorationMap::draw(const explore::Atlas& atlas, const explore::Position& ship,
                          explore::Navigation& nav, float spaceVisibility) {
    using namespace explore;
    if (!nav.mapOpen) {
        drawFlightStrip(atlas, ship, nav, spaceVisibility);
        return;
    }
    const auto display = ImGui::GetIO().DisplaySize;
    ImGui::SetNextWindowSize({std::min(960.f, display.x * 0.96f), std::min(680.f, display.y * 0.94f)},
                             ImGuiCond_Always);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {16, 12});
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, {9, 4});
    ImGui::PushStyleColor(ImGuiCol_WindowBg, IM_COL32(11, 22, 30, 249));
    ImGui::PushStyleColor(ImGuiCol_Button, IM_COL32(32, 54, 65, 255));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(46, 82, 90, 255));
    ImGui::PushStyleColor(ImGuiCol_Header, IM_COL32(41, 75, 82, 255));
    ImGui::SetNextWindowPos({display.x * 0.5f, display.y * 0.5f}, ImGuiCond_Always, {0.5f, 0.5f});
    if (!ImGui::Begin("Navigation atlas", &nav.mapOpen,
                      ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoSavedSettings)) {
        ImGui::End();
        ImGui::PopStyleColor(4);
        ImGui::PopStyleVar(2);
        return;
    }

    ImGui::TextColored({0.50f, 0.79f, 0.82f, 1}, "NAVIGATION ATLAS");
    ImGui::SameLine(ImGui::GetWindowWidth() - 78);
    if (ImGui::SmallButton("Close [G]")) nav.mapOpen = false;
    ImGui::PushFont(nullptr, 28);
    const char* title = level_ == 0   ? "Local Group"
                        : level_ == 1 ? atlas.galaxies[galaxy_].name.c_str()
                                      : atlas.systems[system_].name.c_str();
    ImGui::TextUnformatted(title);
    ImGui::PopFont();
    ImGui::TextDisabled("D-pad: select   A: open / fly   B: back   X: approach   Y: warp   RB: time scale");
    if (ImGui::Button("Universe")) level_ = 0;
    ImGui::SameLine();
    if (ImGui::Button(atlas.galaxies[galaxy_].name.c_str())) level_ = 1;
    ImGui::SameLine();
    if (ImGui::Button(atlas.systems[system_].name.c_str())) level_ = 2;
    ImGui::SameLine();
    if (ImGui::Button("Locate ship")) locate(atlas, ship);
    ImGui::SameLine();
    if (ImGui::Button("Survey log")) ImGui::OpenPopup("Survey log");
    if (ImGui::BeginPopup("Survey log")) {
        if (nav.surveyed.empty()) ImGui::TextUnformatted("Approach a body and press F to record a survey.");
        for (auto a : nav.surveyed) {
            const auto& body = atlas.at(a);
            const auto& system = atlas.systems[a.system];
            const auto label = system.name + " / " + body.name;
            if (ImGui::Selectable(label.c_str())) {
                nav.selected = a;
                system_ = a.system;
                galaxy_ = system.galaxy;
                level_ = 2;
                if (!hasSurface(body.kind)) nav.approach = Approach::StandOff;
            }
        }
        ImGui::EndPopup();
    }
    ImGui::Separator();

    const auto& sys = atlas.systems[system_];
    std::vector<ChartPoint> points;
    glm::dvec3 center(0);
    double unit = 1;
    if (level_ == 0) {
        for (int i = 0; i < int(atlas.galaxies.size()); ++i) {
            const auto& g = atlas.galaxies[i];
            points.push_back({i, g.name, g.pc, i == atlas.systems[ship.system].galaxy, i == galaxy_, false});
            center += g.pc;
        }
        center /= double(points.size());
    } else if (level_ == 1) {
        // Plot a readable deterministic sample while retaining the selected and
        // current systems. The full catalog remains navigable with the D-pad.
        for (int i = 0; i < int(atlas.systems.size()); ++i) {
            const auto& s = atlas.systems[i];
            if (s.galaxy != galaxy_) continue;
            const bool keep = i == ship.system || i == system_ || (i % 32 == 0);
            if (keep) points.push_back({i, s.name, s.pc, i == ship.system, i == system_, false});
        }
    } else {
        center = sys.bodies[sys.primary].km;
        unit = kmPerAu * 0.1;
        for (int i = 0; i < int(sys.bodies.size()); ++i) {
            const auto& b = sys.bodies[i];
            Address a{system_, i};
            points.push_back({i, b.name, b.km, false, a == nav.selected, nav.surveyed.contains(a)});
        }
    }

    static const std::string shipLabel = "Your ship";
    const auto& active = atlas.systems[ship.system];
    // Include the ship where its offset is resolvable at the current chart scale.
    if ((level_ == 2 && system_ == ship.system) || (level_ == 1 && active.galaxy == galaxy_)) {
        auto shipPoint = level_ == 2 ? ship.km : active.pc + ship.km / kmPerPc;
        points.push_back({-1, shipLabel, shipPoint, true, false, false});
    }
    int picked = -1;
    float height = std::max(110.f, ImGui::GetContentRegionAvail().y - 147.f);
    ImGui::BeginChild("Plot", {std::max(90.f, ImGui::GetContentRegionAvail().x * 0.65f), height});
    picked = plot(points, level_, center, unit);
    ImGui::EndChild();
    ImGui::SameLine();
    ImGui::BeginChild("Destinations", {0, height});
    const char* headings[] = {"GALAXIES", "STAR SYSTEMS", "SYSTEM OBJECTS"};
    ImGui::TextColored({0.50f, 0.79f, 0.82f, 1}, "%s", headings[level_]);
    if (level_ == 1) {
        ImGui::TextDisabled("%d deterministic systems in this galaxy", generatedSystemsPerGalaxy);
        ImGui::TextDisabled("Coordinates and planets are seeded from their system address");
    }
    for (const auto& p : points) {
        if (p.index < 0) continue;
        if (ImGui::Selectable(p.name.c_str(), p.selected)) picked = p.index;
    }
    ImGui::EndChild();

    if (picked >= 0) {
        if (level_ == 0) {
            galaxy_ = picked;
            for (int i = 0; i < int(atlas.systems.size()); ++i)
                if (atlas.systems[i].galaxy == picked) {
                    system_ = i;
                    break;
                }
            nav.selected = {system_, atlas.systems[system_].primary};
            nav.approach = Approach::StandOff;
            level_ = 1;
        } else if (level_ == 1) {
            system_ = picked;
            nav.selected = {system_, atlas.systems[system_].primary};
            nav.approach = Approach::StandOff;
            level_ = 2;
        } else {
            nav.selected = {system_, picked};
            if (!hasSurface(atlas.at(nav.selected).kind)) nav.approach = Approach::StandOff;
        }
    }
    ImGui::Separator();
    const auto& body = atlas.at(nav.selected);
    ImGui::PushFont(nullptr, 20);
    ImGui::TextUnformatted(body.name.c_str());
    ImGui::PopFont();
    ImGui::SameLine();
    ImGui::TextDisabled("%s", description(body.kind));
    const auto range = distanceText(glm::length(atlas.displacementKm(ship, nav.selected)));
    ImGui::Text("Range  %s    Radius  %s    %s", range.c_str(), distanceText(body.radius).c_str(),
                nav.surveyed.contains(nav.selected) ? "Surveyed" : "Unsurveyed");
    if (ImGui::RadioButton("Stand-off", nav.approach == Approach::StandOff)) nav.approach = Approach::StandOff;
    ImGui::SameLine();
    ImGui::BeginDisabled(!hasSurface(body.kind));
    if (ImGui::RadioButton("Low pass  /  2 km", nav.approach == Approach::LowPass))
        nav.approach = Approach::LowPass;
    ImGui::EndDisabled();
    ImGui::PushStyleColor(ImGuiCol_Button, IM_COL32(41, 95, 94, 255));
    if (nav.charging) {
        if (ImGui::Button("Cancel warp")) nav.cancel();
    } else if (ImGui::Button("Engage warp [J]"))
        nav.engage();
    ImGui::PopStyleColor();
    ImGui::SameLine();
    const std::string clock = "Travel time " + std::to_string(nav.warpTimeScale) + "x";
    if (ImGui::SmallButton(clock.c_str())) input(MapInput::TimeScale, atlas, nav);
    const double seconds = chargeSeconds + std::max(5.0, 1.0 + glm::length(atlas.displacementKm(ship, nav.selected)) / (kmPerLy * nav.warpTimeScale));
    ImGui::TextDisabled("Cruise 1 ly/s   /   estimated %.0f s at %dx", seconds, nav.warpTimeScale);
    ImGui::End();
    ImGui::PopStyleColor(4);
    ImGui::PopStyleVar(2);
}
} // namespace relsim::render
#endif
