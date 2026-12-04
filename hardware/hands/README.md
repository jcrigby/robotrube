# Rube's hands

Two driven rubber wheels press the blank onto the scroll saw's table,
one either side of the blade, like a person's two hands. Both forward
feeds the wood into the blade; one faster than the other turns it about
the blade. Those are the simulator's two actions, feed and turn, as two
wheel speeds:

    left = feed - turn × 35 mm        right = feed + turn × 35 mm

The whole rig, and why this design over an XY table or a robot arm, is
in the hardware plan (Claude Doc "Building Rube: hardware plan for the
scroll saw rig"). This folder is the model of the mechanical part,
drawn with [offkilter](https://github.com/jcrigby/offkilter) the way
its examples are drawn.

```sh
git clone https://github.com/jcrigby/offkilter ../offkilter
(cd ../offkilter && cargo build --release -p ok-mcp)
OFFKILTER=../offkilter python3 hardware/hands/build.py
```

It writes `out/hands.okpart` (open it in the offkilter client),
the pictures below, `out/wheel.stl` (the wheel's hub, to print with a
TPU tyre or an O-ring in place of rubber) and `out/hands.json`.

| the bridge's beam cut away | from above |
|---|---|
| ![The saw table with the blade, the saw's upper arm reaching over it, and a blank; either side of the blade a wheel on the end of a plywood arm, the motor on the arm's outer face, a weight box on each arm, and the camera hanging over the front of the blade](out/hands-close.png) | ![From above: the bridge across the front of the table, the two arms reaching back to the blade either side of it, the blank under them](out/hands-top.png) |

![The whole rig: the bridge on two feet across the front of the table, the arms, wheels, motors and weights under it, the camera on a post and bar, the saw's upper arm](out/hands-iso.png)

Nothing is built. The saw's table and arm sizes are guesses.

## How it goes together

1. **The bridge.** A 3/4 in plywood beam across the front of the
   table, 70 mm up on two feet that clamp to the table's front corners,
   so the blank passes under it.
2. **Two hinged arms.** 1/2 in plywood on edge, hinged on a pin through
   a block that hangs from the beam, 160 mm in front of the blade. They
   reach back past the blade, one each side, 35 mm out from it.
3. **A motor on each arm's outer face**, its shaft through the arm, the
   wheel on the shaft. The hinge is at the wheel's axle height, so the
   wheel rides straight up and down over whatever thickness of wood.
4. **A box of lead shot on each arm** presses its wheel down: 1.5 kg
   100 mm out from the hinge gives about 12 N at the wheel, with the
   motor's own weight. Slide it toward the wheel for more. Springs
   would do the same but need something to pull from.
5. **The camera** hangs from a post and bar on the beam, 95 mm in
   front of the blade and 100 mm over the wood, looking down at about
   45°.

## What came out

| | |
|---|---|
| each wheel from the blade | 35 mm |
| the wheels | 50 mm across, 10 wide |
| the fastest turn the sim asks for (120°/s) | 73 mm/s at the rim, 28 rpm |
| the fastest feed (6 mm/s) | 2.3 rpm |
| one step at 16 microsteps | 0.05 mm at the rim |
| press on each wheel | about 12 N |
| the camera to the blade | 138 mm |
| a motor's underside over a 12 mm blank | 3.9 mm: the tightest clearance |
| the arms' undersides over the blank | 10 mm |
| the blank | 200 mm square for the 100 mm pattern: 50 mm all round for the wheels |

## Measure these first

| what | in the model | how to check |
|---|---|---|
| the saw's table: across, blade to front edge, blade to back | 590, 200, 220 mm, `TABLE` | tape measure. The bridge's feet stand on the front corners |
| the saw's upper arm: its underside over the table, and wide | 95 and 50 mm, `ARM` | ruler, arm down at the 12 mm blank. Motors, weights and camera must clear it |
| the hold-down foot's width | not drawn; the wheels sit 35 mm out | callipers. Move `WHEEL_X` out if the foot is wider than 50 mm |
| the motors: body length and shaft | 40 and 24 mm, `MOTOR` | the motor's sheet. A shorter shaft won't reach through the wheel; the script says so |
| the wheel's press | 12 N, `WEIGHT_KG` and `WEIGHT_Y` | a kitchen scale under the wheel. Start here and add until the wood stops chattering |

## Next

- A lift lever under both arms, with a switch that tells the Pico the
  wheels are up.
- The wheel's hub with a tyre groove and a set screw on the motor
  shaft's flat (`wheel.stl` is a plain disc for now).
- A clear guard over both wheels.
