// AR-Nerve-Block-3D — Parametric N-Wire Ultrasound Spatial Calibration Tank
// License: CERN-OHL-S v2 (Open Hardware)
// Units: millimeters (mm)
//
// Wire Geometry (known in Tank frame):
//   Layer 1 (z_depth = 18 mm from top rim):
//     Parallel wire 1: x = -20 mm, y in [-35, +35]
//     Diagonal wire 2: (-20, -35) -> (+20, +35)
//     Parallel wire 3: x = +20 mm, y in [-35, +35]
//   Layer 2 (z_depth = 34 mm from top rim):
//     Parallel wire 4: x = -20 mm, y in [-35, +35]
//     Diagonal wire 5: (+20, -35) -> (-20, +35)
//     Parallel wire 6: x = +20 mm, y in [-35, +35]

$fn = 32;

tank_w = 90;      // X width (mm)
tank_l = 80;      // Y length (mm)
tank_h = 56;      // Z height (mm)
wall = 4;
wire_hole_d = 1.2;

module n_wire_tank() {
    difference() {
        // Outer shell
        translate([-tank_w/2, -tank_l/2, 0])
            cube([tank_w, tank_l, tank_h]);

        // Inner water cavity
        translate([-(tank_w/2 - wall), -(tank_l/2 - wall), wall])
            cube([tank_w - 2*wall, tank_l - 2*wall, tank_h]);

        // Wire holes along Y-walls (front y = -tank_l/2, back y = +tank_l/2)
        for (z_hole = [tank_h - 18, tank_h - 34]) {
            for (x_hole = [-20, 20]) {
                translate([x_hole, 0, z_hole])
                    rotate([90, 0, 0])
                        cylinder(h = tank_l + 6, d = wire_hole_d, center = true);
            }
        }
    }

    // Mounting flange for AprilTag Phantom Reference Marker (40x40 mm flat pad)
    translate([tank_w/2, -20, tank_h - 6])
        cube([42, 40, 6]);
}

n_wire_tank();
