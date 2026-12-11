#pragma once

#include "app/exploration.hpp"

namespace relsim::render {

enum class MapInput { Previous, Next, Open, Back, Approach, Warp, TimeScale };

class ExplorationMap {
  public:
    void input(MapInput key, const explore::Atlas& atlas, explore::Navigation& nav);
    void draw(const explore::Atlas& atlas, const explore::Position& ship, explore::Navigation& nav,
              float spaceVisibility);
    void locate(const explore::Atlas& atlas, const explore::Position& ship);

  private:
    int level_ = 2; // Universe, galaxy, system
    int galaxy_ = 0;
    int system_ = 0;
};

} // namespace relsim::render
