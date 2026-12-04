#!/usr/bin/env python3
"""Rube's hands: two driven rubber wheels that press a blank onto the
scroll saw's table, one either side of the blade, on a plywood bridge
clamped to the table. Both wheels forward feed the wood into the blade;
one faster than the other turns it about the blade. That is the
simulator's two actions (feed, turn) as two wheel speeds:

    left = feed - turn * WHEEL_X        right = feed + turn * WHEEL_X

Drawn with offkilter (github.com/jcrigby/offkilter) through its MCP
server, the way its examples are. Needs an offkilter checkout with the
release ok-mcp built:

    git clone https://github.com/jcrigby/offkilter ../offkilter
    (cd ../offkilter && cargo build --release -p ok-mcp)
    OFFKILTER=../offkilter python3 hardware/hands/build.py

Writes out/hands.okpart (open it in the offkilter client), pictures,
out/wheel.stl (the hub to print, tyre in TPU or an O-ring) and
out/hands.json with the numbers the plan rests on.

Frame: the origin is where the blade meets the saw table's top. x to the
right as you stand at the saw, y away from you (the way the wood feeds,
toward the saw's back), z up. Nothing of the saw except the table and
blade has been measured; README.md lists what to measure first.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OFFKILTER = os.environ.get("OFFKILTER", os.path.join(HERE, "..", "..", "..", "offkilter"))
sys.path.insert(0, os.path.join(OFFKILTER, "examples"))
os.environ.setdefault("OK_MCP", os.path.join(OFFKILTER, "target", "release", "ok-mcp"))
from okmcp import Mcp, Part  # noqa: E402

OUT = os.path.join(HERE, "out")

# The saw: a DeWalt DW788. Only the published specs are known; the table's size and the arm's height are guesses.
TABLE = (590.0, 200.0, 220.0, 20.0)  # across, blade to front edge, blade to back edge, thick. GUESS: measure
BLADE = (1.4, 0.6)              # a #5 blade, across and thick, as the simulator's
ARM = (50.0, 95.0, 50.0)        # the saw's upper arm over the blade: wide, underside over the table, deep. GUESS: measure

# The work. The simulator's blank is 12 mm hardwood; the wheels want 50 mm of wood round the pattern on every side.
BLANK_T = 12.0
PATTERN, MARGIN = 100.0, 50.0   # the 4 in lid's pattern, and the wood left round it so a wheel never runs off the edge

# The wheels. WHEEL_X is the simulator's turning lever: the sim's fastest turn needs WHEEL_X * 120 deg/s at the rim.
WHEEL_X = 35.0                  # from the blade to each wheel's middle; clears the saw's hold-down foot
WHEEL_R, WHEEL_W = 25.0, 10.0   # a 50 mm printed hub with its tyre, and wide
HUB_BORE = 5.0                  # a NEMA 17's shaft
FEED_MAX, TURN_MAX = 6.0, 120.0  # mm/s and deg/s: the simulator's action limits (rube/scroll_saw_env.py)

# The arms: 1/2 in plywood standing on edge, hinged at the bridge, each carrying its motor on its outer face.
PLY, T12 = 19.05, 12.7
ARM_GAP = 0.5                   # between a wheel and its arm
ARM_TAIL, ARM_DOWN, ARM_UP = 25.0, 15.0, 30.0  # the arm past the wheel's axle toward the saw, and below and above the axle
HINGE_Y = -160.0                # the hinge pin, in front of the blade
MOTOR = (42.3, 40.0, 24.0)      # a NEMA 17: square, body long, shaft out of its face
MOTOR_KG = 0.28

# The weights: a box of lead shot on each arm presses its wheel down (springs would do, but need somewhere to pull from).
WEIGHT = (20.0, 60.0, 50.0)     # across, along, high
WEIGHT_Y = -60.0                # its middle along the arm; slide it toward the wheel for more
WEIGHT_KG = 1.5

# The bridge: a 3/4 in beam on two feet that clamp to the table's front corners, high enough for the blank to pass under.
BRIDGE_Y = -185.0               # the beam's front face
BRIDGE_UNDER, BRIDGE_H = 70.0, 60.0
FOOT = (PLY, 70.0)              # a foot: across, along

# The camera: a Pi Camera Module 3 hung from the beam, in front of the blade, looking down and back at it.
CAM = (25.0, 12.0, 24.0)        # across, deep, high: the board
CAM_AT = (-95.0, 112.0)         # its lens, y and z
G = 9.81


def box(p, name, x, y, z):
    s = p.sketch("top", z[0], name + " sketch")
    p.rect(s, (x[0], y[0]), (x[1], y[1]))
    p.extrude(s, z[1] - z[0], name=name)


def along_x(p, name, x0, length, draw):
    """A body drawn on a plane square to x at x0 (sketch u = world y, v = world z), extruded `length` toward +x."""
    s = p.sketch("right", x0, name + " sketch")
    draw(s)
    p.extrude(s, length, name=name)
    return s


def main():
    os.makedirs(OUT, exist_ok=True)
    axle_z = BLANK_T + WHEEL_R
    arm_x = (WHEEL_X + WHEEL_W / 2 + ARM_GAP, WHEEL_X + WHEEL_W / 2 + ARM_GAP + T12)
    motor_x = (arm_x[1], arm_x[1] + MOTOR[1])
    shaft_tip = arm_x[1] - MOTOR[2]
    if shaft_tip > WHEEL_X - WHEEL_W / 2:
        raise SystemExit("the motor's shaft doesn't reach through the wheel")
    motor_z = (axle_z - MOTOR[0] / 2, axle_z + MOTOR[0] / 2)
    arm_z = (axle_z - ARM_DOWN, axle_z + ARM_UP)
    hinge_z = axle_z
    bridge_x = TABLE[0] / 2 - 10.0
    blank_y0 = -(PATTERN / 2 + MARGIN)

    mcp = Mcp(os.path.join(OUT, "hands.okpart"))
    mcp.call("create_document", {"name": "hands"})
    p = Part(mcp, 1, "hands")

    # The saw, for reference: its table, blade and upper arm.
    box(p, "saw table", (-TABLE[0] / 2, TABLE[0] / 2), (-TABLE[1], TABLE[2]), (-TABLE[3], 0.0))
    box(p, "blade", (-BLADE[0] / 2, BLADE[0] / 2), (-BLADE[1] / 2, BLADE[1] / 2), (-TABLE[3] - 20.0, ARM[1]))
    box(p, "saw upper arm", (-ARM[0] / 2, ARM[0] / 2), (-15.0, TABLE[2]), (ARM[1], ARM[1] + ARM[2]))
    # The work: an oversize blank, part way through a cut.
    side = PATTERN + 2 * MARGIN
    box(p, "blank", (-side / 2 + 20.0, side / 2 + 20.0), (blank_y0 + 40.0, blank_y0 + 40.0 + side), (0.0, BLANK_T))

    for sign, tag in ((1, "right"), (-1, "left")):
        def xs(a, b):
            return (min(sign * a, sign * b), max(sign * a, sign * b))
        wx = xs(WHEEL_X - WHEEL_W / 2, WHEEL_X + WHEEL_W / 2)
        if tag == "right":
            wheel_body = len(p.bodies())          # bodies are named "Part n" in drawing order; export takes the index
        along_x(p, f"wheel {tag}", wx[0], WHEEL_W, lambda s: (p.circle(s, (0.0, axle_z), WHEEL_R), p.circle(s, (0.0, axle_z), HUB_BORE / 2)))
        ax = xs(*arm_x)
        along_x(p, f"arm {tag}", ax[0], T12, lambda s: (p.rect(s, (HINGE_Y - 10.0, arm_z[0]), (ARM_TAIL, arm_z[1])),
                                                         p.circle(s, (0.0, axle_z), 11.0), p.circle(s, (HINGE_Y, hinge_z), 4.0)))
        mx = xs(*motor_x)
        along_x(p, f"motor {tag}", mx[0], MOTOR[1], lambda s: p.rect(s, (-MOTOR[0] / 2, motor_z[0]), (MOTOR[0] / 2, motor_z[1])))
        # the hinge: a block hung from the beam beside the arm's front end, a pin through both
        hx = xs(arm_x[1], arm_x[1] + PLY)
        box(p, f"hinge block {tag}", hx, (BRIDGE_Y, HINGE_Y + 15.0), (hinge_z - 10.0, BRIDGE_UNDER))
        box(p, f"weight {tag}", xs(arm_x[0] - (WEIGHT[0] - T12) / 2, arm_x[1] + (WEIGHT[0] - T12) / 2),
            (WEIGHT_Y - WEIGHT[1] / 2, WEIGHT_Y + WEIGHT[1] / 2), (arm_z[1], arm_z[1] + WEIGHT[2]))
        box(p, f"foot {tag}", xs(bridge_x - FOOT[0], bridge_x), (BRIDGE_Y - 25.0, BRIDGE_Y - 25.0 + FOOT[1]), (0.0, BRIDGE_UNDER))

    box(p, "bridge beam", (-bridge_x, bridge_x), (BRIDGE_Y, BRIDGE_Y + PLY), (BRIDGE_UNDER, BRIDGE_UNDER + BRIDGE_H))
    # the camera: a post up from the beam, a bar back over the work, a drop to the camera board
    top = BRIDGE_UNDER + BRIDGE_H
    box(p, "camera post", (-8.0, 8.0), (BRIDGE_Y, BRIDGE_Y + PLY), (top, top + 70.0))
    box(p, "camera bar", (-8.0, 8.0), (BRIDGE_Y + PLY, CAM_AT[0] + CAM[1]), (top + 55.0, top + 70.0))
    box(p, "camera drop", (-4.0, 4.0), (CAM_AT[0] - CAM[1], CAM_AT[0] + CAM[1]), (CAM_AT[1] + CAM[2] / 2, top + 55.0))
    box(p, "camera", (-CAM[0] / 2, CAM[0] / 2), (CAM_AT[0] - CAM[1] / 2, CAM_AT[0] + CAM[1] / 2), (CAM_AT[1] - CAM[2] / 2, CAM_AT[1] + CAM[2] / 2))

    bodies = p.bodies()
    print(bodies)
    for view in ("iso", "top", "front", "right"):
        p.screenshot(os.path.join(OUT, f"hands-{view}.png"), view=view)
    mcp.call("screenshot", {"tab": 1, "view": "-1,-1.2,1", "section": "y:-150", "fit": "-110,-150,0,110,60,140", "width": 900, "height": 700,
                            "path": os.path.join(OUT, "hands-close.png")})
    mcp.call("export", {"tab": 1, "format": "stl", "path": os.path.join(OUT, "wheel.stl"), "body": wheel_body})

    # The numbers the plan rests on.
    arm_len = -HINGE_Y
    down_n = (MOTOR_KG * G * arm_len + WEIGHT_KG * G * (WEIGHT_Y - HINGE_Y)) / arm_len
    rim_turn = math.radians(TURN_MAX) * WHEEL_X
    nums = {
        "wheel_x_mm": WHEEL_X,
        "wheel_r_mm": WHEEL_R,
        "axle_z_mm": axle_z,
        "motor_under_mm": motor_z[0] - BLANK_T,
        "arm_under_mm": arm_z[0] - BLANK_T,
        "hinge_block_under_mm": hinge_z - 10.0 - BLANK_T,
        "shaft_tip_x_mm": shaft_tip,
        "rim_speed_fastest_turn_mm_s": round(rim_turn, 1),
        "rpm_fastest_turn": round(rim_turn / (2 * math.pi * WHEEL_R) * 60, 1),
        "rpm_fastest_feed": round(FEED_MAX / (2 * math.pi * WHEEL_R) * 60, 2),
        "rim_mm_per_step_16_microsteps": round(2 * math.pi * WHEEL_R / 3200, 3),
        "downforce_per_wheel_n": round(down_n, 1),
        "camera_to_blade_mm": round(math.hypot(CAM_AT[0], CAM_AT[1] - BLANK_T), 1),
        "camera_look_down_deg": round(math.degrees(math.atan2(CAM_AT[1] - BLANK_T, -CAM_AT[0])), 1),
        "blank_mm": side,
        "bridge_span_mm": 2 * bridge_x,
    }
    with open(os.path.join(OUT, "hands.json"), "w") as f:
        json.dump(nums, f, indent=2)
    print(json.dumps(nums, indent=2))
    mcp.close()


if __name__ == "__main__":
    main()
