// AR-Nerve-Block-3D — Multi-Face Bedside WorldAnchor Rig (AprilTag 36h11)
// License: CERN-OHL-S v2 (Open Hardware)
// Units: millimeters (mm)
//
// Three 45-degree angled faces allow Operator, Assistant, and Instructor AR glasses
// standing on opposite sides of the bed to lock onto the exact same World Frame W.

$fn = 32;

base_d = 76;
base_h = 6;
face_w = 38;
face_h = 38;
face_t = 3;

module anchor_face(angle_z) {
    rotate([0, 0, angle_z])
        translate([0, 22, base_h])
            rotate([35, 0, 0])
                translate([-face_w/2, 0, 0])
                    cube([face_w, face_t, face_h]);
}

module world_anchor_rig() {
    // Weighted circular base (can attach medical tape or bedside clamp)
    cylinder(h = base_h, d = base_d);

    // 3 faces spaced 120 deg apart for 360-deg multi-user AR visibility
    anchor_face(0);
    anchor_face(120);
    anchor_face(240);
}

world_anchor_rig();
