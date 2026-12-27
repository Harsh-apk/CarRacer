#pragma once

#include "track.hpp"

namespace apex {

struct CarMeshSet {
    MeshData body;        // glossy painted bodywork (tinted per livery)
    MeshData accent;      // racing stripe, wing endplates, mirrors (tinted accent)
    MeshData darkTrim;    // splitter, diffuser, side skirts, undertray, grilles
    MeshData glass;       // tinted reflective cockpit canopy
    MeshData headlights;  // emissive front LEDs
    MeshData brakeLights; // emissive rear tailbar (boosted on brake)
    MeshData wheelTire;   // rubber tire centered at origin, axis along X
    MeshData wheelRim;    // metallic alloy rim & spokes centered at origin, axis along X
    MeshData flame;       // nitro exhaust flame cone
};

CarMeshSet buildCarMeshSet();

} // namespace apex
