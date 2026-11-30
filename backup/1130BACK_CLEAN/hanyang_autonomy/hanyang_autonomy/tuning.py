"""Every tuned constant for the participant node, in one place.

Split out of main_node.py so the knobs can be read and changed without
scrolling past the code that uses them. The comments are the tuning log:
each value records the run that produced it, so nothing here is arbitrary
and nothing should be "tidied up" without a trace to back the new number.

The sections match the modules: geometry/lights are read by vision.py,
control by control.py, lidar by lidar.py. Speed caps that belong to an
obstacle (AVOID_SPEED, CRAWL_SPEED, ...) are listed under lidar but applied
in control.py, which is where all the speed limits are combined.
"""
import os as _os

# ---------------------------------------------------------------- geometry
IMAGE_CENTRE = 320.0
SCAN_ROWS = (330, 310, 290, 270, 250, 230, 210)   # bottom-up: anchor walks up
BAND = 1                          # take +/- BAND rows around each scan row
NEAR_ROW = 290                    # rows at or below this count as "near"
FAR_ROW = 250                     # rows at or above this count as "far"
FAR_WEIGHT = 0.6                  # lookahead dominates the steering error
MIN_ROAD_RUN = 40                 # px: narrower than this is not a road run
# Lane paint, kerb joints and shadows cut the asphalt into pieces, and which
# piece the anchor lands in flips between frames: at y=290 the selected run
# jumped 0-429 then 289-572 on consecutive samples, moving the aim point 216 px.
# Bridging gaps this small keeps the run the whole carriageway.
GAP_MERGE = 30                    # px of non-road that does not end a run
ANCHOR_SLEW = 45                  # px the aim point may move between rows
# A run further than this from the aim point is not our road. The slew limit
# alone could not stop the jump, because the aim point is afterwards clamped
# back inside the chosen run and that clamp wins.
RUN_MAX_DIST = 120
ERROR_SCALE_PX = 160.0            # px of offset that counts as an error of 1.0
ERROR_CLAMP = 1.5                 # a partly hidden road must not explode the error

# Asphalt is dark and nearly grey; grass, kerbs, buildings and cones are not.
ROAD_MAX_V = 110                  # TUNE: measured asphalt V ~46
ROAD_MAX_S = 70                   # TUNE: measured asphalt S ~16
# - in sunlight. Inside a building's shadow the asphalt is lit by the blue sky
# alone, so it stays dark but takes the sky's colour: measured H 107-108,
# S 83-105, V 24-39, against H 107-135, S 12-34, V 36-58 outside the shadow.
# S <= 70 therefore threw the shadowed part of the carriageway away, the run
# ended at the shadow line, and the aim point chased the sunlit strip - which
# is what walked the car off the road into a building about 30 s in. On the
# recorded frames from that corner the shadow was most of the road ahead.
# Nothing else in the scene is both this dark and this blue: the sky shares the
# hue but sits at V~161, grass at H~58, kerbs and cones below H 25, and the
# darkest blue windows measured V 62-144.
SHADOW_MAX_V = 60                 # shadowed asphalt measured V 24-39
SHADOW_MAX_S = 140                # dark blue paintwork is more saturated
SHADOW_HUE = (95, 140)            # the sky's cast

# The orange centre line is recorded, not steered by. Holding one lane used to
# cost a half-lane of offset to the right of this paint (72 px at y=230 rising
# to 157 px at y=290) and, wherever the white edge line showed, a target
# measured in from that line instead. Both are gone: paint contact is not
# scored, leaving the carriageway is, and an aim point pressed up against the
# right-hand edge of the road is exactly the one that puts the car into a kerb
# or a building the moment the drivable run is cut short on that side. The
# dashes are still read at one row, so a trace can answer "which side of the
# paint were we on?" without replaying camera frames.
YELLOW_LO, YELLOW_HI = (12, 70, 90), (38, 255, 255)
YELLOW_ROW_BAND = 3               # rows either side; dashes are sparse
# (not YELLOW_BAND - the traffic-light section already uses that name for a
#  hue range, and the later definition silently won.)
YELLOW_NEAR = 90                  # px from the anchor, so cones are not lines
YELLOW_REPORT_ROW = 290           # row whose centre-line x goes into the trace

# ---------------------------------------------------------------- control
# Fitted to a 20 Hz trace of a 60 s autonomous run. The error autocorrelates
# at 0.96 one tick out, so the weave is real vehicle motion, not measurement
# noise, and the loop oscillated at 0.15 Hz (6.6 s period) with Kp=48, Kd=8.
# Steering -> lateral position is a double integrator, so P alone cannot damp
# it: from w_n=0.94 rad/s the plant gain is 0.0185, giving Kd = 2*z*w_n/k for
# damping ratio z. Kp=30 -> w_n=0.75 rad/s, and z=0.7 wants Kd~56.
# Kd=50 with a one-tick derivative drove the steering into the 200 units/s
# rate limit 45% of the time (was 14%), so the wheel could never reach the
# commanded angle and the D term stopped damping and started slamming.
# The derivative is now measured over a window, not one 50 ms tick, and the
# D contribution is bounded by STEER_KD * DERIV_CLAMP = 45 units.
STEER_KP = 30.0
STEER_KD = 25.0
# The command, not the corner, was hitting the 200 units/s rate limit: the
# Ki=8/Kc=45 run saturated 24% of the time even where |curvature| < 0.11, so
# slowing for bends would not have helped. Smoothing the target before the
# rate limiter cut saturation from 20% to 6% without shrinking the steering,
# which then bought room to raise the gains.
STEER_TARGET_SMOOTH = 0.35
# The course is a loop, so there is almost always a steady curvature pulling
# the car off centre, and PD on a double integrator cannot remove a constant
# disturbance: the Kp25/Kd20 run held a median |error| of 0.674 (about 108 px)
# the whole way round. The integral term cancels that bias; it is clamped and
# reset on measurement loss so it cannot wind up.
STEER_KI = 12.0
INTEGRAL_CLAMP = 2.5              # contributes at most 30 units
# Curvature feedforward. On the sharpest fifth of the Kp25/Kd20 run the median
# |error| was 0.969 - about 155 px wide of centre - while the wheel only
# reached 27.6 of the 100 available, so the car ran wide through every bend
# instead of turning into it. Steering on the curvature the far rows already
# report anticipates the bend rather than waiting for the error to build.
STEER_KC = 70.0                   # median |curv| 0.393 -> about +28 units
# Curvature is a difference of two noisy row errors, so on a straight it still
# wanders (0.042 per tick, which Kc turns into 2.9 units of steering jitter -
# more than the P term contributes). A 0.10 deadband removes that on paper but
# made the car worse on the road: straight-line steering std went 30.6 -> 36.2
# and median |error| 0.231 -> 0.398, because the term now switches on and off
# around the threshold and that step is its own disturbance. Left at 0.
CURVE_DEADBAND = 0.0
# Curvature is far-row error minus near-row error, and a close obstacle
# breaks that subtraction. Worked out from the camera geometry (1.18 m up,
# 299.6 px focal, principal row 180) the scan rows look at:
#   y=330 2.4 m   y=310 2.7 m   y=290 3.2 m   <- "near"
#   y=250 5.1 m   y=230 7.1 m   y=210 11.8 m  <- "far"
# So a stopped car three metres ahead sits squarely in the near rows while
# the far rows still see road past it. It is not road-coloured, so it cuts
# the near rows' drivable run and shifts their aim point away from itself;
# the far rows do not move; and the difference reads as a bend that is not
# there. Measured over the runs: median |curvature| is 0.111-0.196 on open
# road and 0.425-0.556 at the stopped car, with rows still 6-7, so nothing
# else flags the reading as bad.
# STEER_KC then steers at the phantom bend - INTO the obstacle. During the
# grind the terms were lane -6..-10, pass +18..+27, curvature -29..-50:
# the pass was pushing the right way and losing to a measurement artefact.
# The fix is to stop trusting curvature when something is close enough to
# be making it, rather than to shout louder with STEER_KA - which was tried
# at 140 and made everything worse, because it left the cause in place.
CURVE_TRUST_RANGE = 6.0           # m: beyond this the reading is the road's
CURVE_TRUST_FULL = 3.0            # m: at this range the near rows are all obstacle
CURVE_TRUST_MIN = 0.15            # what is left of STEER_KC at that point
STEER_SLEW = 10.0                 # 200 units/s limit at 20 Hz -> 10 per tick
ERROR_SMOOTH = 0.4                # EMA time constant ~0.1 s, far below 6.6 s
DERIV_WINDOW = 0.25               # s: long enough to see 0.15 Hz, short enough to lead
DERIV_CLAMP = 1.5
# Raised from 11.0 on the trace14 run's own numbers: the bend factor stayed
# under 0.3 for 74% of the lap and under 0.4 for 88%, mean |error| was 0.095
# against a clamp of 1.5, and the wheel touched +/-100 for one tick in 95 s -
# the loop was nowhere near its limits. Replaying the speed law below over that
# lap's recorded (error, curvature) lifts the mean lane speed 9.3 -> 11.6 m/s
# for a worst-corner cost of 3.8 -> 4.1 m/s.
# 19.44 m/s is the 70 km/h the qualifier needs; the cap is 22.22 (80 km/h).
BASE_SPEED = 19.44                # m/s on a straight (max allowed 22.22)
MIN_SPEED = 3.0                   # TUNE: m/s through a bend
# Every gain above was fitted against a 6-7 m/s trace. Lateral travel per
# unit of steering grows with speed, so carrying those numbers up to 11 m/s
# would raise the loop gain by about the same factor and bring back the
# 0.15 Hz weave they were fitted to kill. Scaling them by the speed they were
# measured at keeps the loop where it was tuned; the clamp stops the term
# exploding while the car is creeping or stopped.
GAIN_REF_SPEED = 7.0              # m/s the gains above were fitted at
# The clamp must sit below GAIN_REF_SPEED / BASE_SPEED or the scaling stops
# working at the top of the speed range and the loop runs hotter than the
# speed its gains were fitted at - the weave they were fitted to kill. At
# BASE_SPEED 19.44 that ratio is 0.360, so 0.35 keeps scaling to the cap.
GAIN_SCALE_MIN = 0.35
GAIN_SCALE_MAX = 1.30
CREEP_SPEED = 0.5                 # m/s below which the wheel cannot work
# Curvature here is (far error - near error); on a normal road it sits around
# 0.2-0.5 from perspective alone, so a gain of 3.0 pinned every lap to
# MIN_SPEED - the first auto run averaged 1.69 m/s because of this.
# Cut back hard: 1.2 was braking for every bend and the car never got to use
# the speed above. The lane loop has the margin for it - over trace14 and
# trace15 the mean |error| was 0.095 against a clamp of 1.5 and the wheel
# reached +/-100 for one tick in 95 s - so the bend term was spending time it
# did not need to spend. The error part of the same sum is what actually
# matters, since a car already off line is the one that runs wide.
CURVE_GAIN = 0.6
ERROR_SLOW = 0.8                  # weight on |error| in the same bend term
# Rows lost means the drivable run broke up - a kerb, a narrowing, or
# something standing in the road - and the camera reports it before the LiDAR
# corridor does. It was put in to catch the cone gate; the rulebook makes that
# section optional and we take the turning section instead, so what it is
# worth now is insurance against the one expensive penalty: leaving the course
# costs +10 s per recovery, against +3 s for a cone. Halved accordingly.
ROWS_SLOW = 0.8                   # bend added per unit fraction of rows lost
BLIND_SPEED = 1.5                 # m/s when no road run is found at all

# ---------------------------------------------------------------- lidar
# The old guard braked for the nearest return inside a +/-15 degree sector,
# which 20 m out is 5.3 m either side of the car: kerbs, poles and parked
# cars that were never in the way. In trace13 one of them held the car at
# 2.5 m/s for four seconds with the road clear ahead. What matters is whether
# the car's own corridor is blocked, and that corridor has a constant width.
CORRIDOR_HALF = 1.2               # m: half the body, plus a margin
# A straight tube along the current heading is not the path the car takes. In
# trace14 it held an obstacle at 22.6 m - outside the brake range, so no brake
# yet - lost it for three ticks as the car rotated through a left-hander, and
# found it again at 3.3 m: the entire 17.6 -> 3.3 m window in which the brake
# was supposed to act. The car passed it at 0.80 m. Flaring the corridor with
# range covers the heading change without going back to the +/-15 degree
# sector, which 20 m out was 5.3 m either side and braked for every kerb.
# Flare alone was not enough. In trace15 the car was mid-left-hander at 11 m/s
# with the wheel at -68 when the corridor went from 24.2 m to 5.7 m in one
# tick and it stopped dead against the thing at 0.80 m - the same failure as
# trace14, because a tube that cannot bend cannot see round a corner however
# wide it is. The corridor now swings into the bend the far rows report.
# Cut back once the swing below took over the job of following the bend. A
# flare of 0.060 made the corridor 3.24 m wide either side at 34 m - a 6.5 m
# box that swallowed kerbs, walls and parked cars that were never in the way.
# trace17 spent 56.7 s of its 80.1 s lap with something in the corridor.
CORRIDOR_FLARE = 0.020            # m of extra half-width per metre of range
CORRIDOR_SWING = 0.45             # TUNE: rad of swing per unit of curvature
CORRIDOR_SWING_MAX = 0.30         # rad: about 17 degrees, 9 m at 30 m
# Curvature is a difference of two noisy row errors and wanders by about 0.1
# on a straight, which without a deadband swung the corridor 1.9 m sideways at
# 20 m - enough to walk it off a cone gate that was dead ahead. Below the
# deadband the corridor points down the nose, where a straight road's
# obstacles actually are.
CORRIDOR_SWING_DEAD = 0.12        # units of curvature that do not move it
OBSTACLE_LOOK = 34.0              # m: BRAKE_RANGE is 31.1 m at 70 km/h
STOP_RANGE = 3.0                  # m: full stop when there is no way round
# Was a full stop "mid-pass; it is not working". It is the stop that was not
# working: a stationary car reads the same frame and the same range for ever,
# so in trace15 and trace16 it parked 0.8 m off the yellow car for 20 s and
# 12.6 s and that was the run. While a side to pass on is known, keep rolling
# at a creep and let the wheel finish the job instead.
BLOCKED_STOP = 1.2                # m: creep, not stop, while mid-pass
SLOW_RANGE = 9.0                  # m: floor under the brake range
BRAKE_TIME = 1.6                  # s of warning, so 17.6 m at 11 m/s
BRAKE_RANGE = max(SLOW_RANGE, BRAKE_TIME * BASE_SPEED)
# Going round. The camera already steers round a stopped car - it is not
# road-coloured, so it cuts the drivable run short - but only once the car
# fills enough of the frame, and by then we have braked to nothing. The
# LiDAR has it at 25 m. A pass aims this far to the side of its own edge.
PASS_CLEARANCE = 1.8              # m from our centre line to the obstacle
PASS_WIDTH = 2.6                  # m of free road a side needs to be usable
SIDE_LIMIT = 3.5                  # m: never aim further off our line than this
# Tried at 5.5 alongside a stronger pass; both went back. At 5.5 the held
# track's floor below also rose to 5.5, so the car went past at 0.80 m still
# doing 5.5 m/s instead of crawling.
AVOID_SPEED = 4.0                 # m/s while actually going round something
CRAWL_SPEED = 1.5                 # m/s of creep while squeezing past something
# Nothing in front of a stopped car ever changes, so every stop needs a way
# out of itself. Both of the last two runs ended parked in front of the yellow
# car with the road clear behind: 20 s and 12.6 s of a 110 s run.
STUCK_TIME = 1.5                  # s held at a standstill before forcing a move
STUCK_STEER = 40.0                # extra units of lock toward the chosen side
# A cone gate is not a car to be gone round. In trace14 neither side of the
# first cone held PASS_WIDTH, so pass_lateral came back None and the brake was
# the only answer left: lap 1 crawled the gate at 2.5 m/s, and lap 2 - having
# seen the cones at 24 m instead of 11 - nudged aside, lost them out of the
# corridor, cancelled the pass and took the open road beside the gate at
# 10 m/s. The span between two bodies is a way through when the car fits.
GATE_WIDTH = 2.0                  # m of span the car needs between two bodies
# AVOID_SPEED applies from here in, not from BRAKE_RANGE: 10.7% of trace14 sat
# at 4 m/s with the pass long since decided and the obstacle 20 m away.
PASS_SPEED_RANGE = 8.0            # m: full avoid speed at or inside this
# The corridor moves with the car, so one detection is not a measurement of
# one object over time - trace14 flipped between a reading and nothing 32
# times in 110 s, engaged and dropped the pass 24 times, and reversed the pass
# side 3 times mid-manoeuvre. Holding the last obstacle and coasting it in at
# our own speed stops the brake and the pass being abandoned mid-way.
TRACK_HOLD = 0.8                  # s to keep coasting an obstacle we lost
TRACK_MATCH = 4.0                 # m of range step that still reads as ours
TRACK_PASSED = 0.3                # m: a coasted track this close is behind us
# The latched side needs a way out of itself, for the same reason the stop
# does. The latch only ever took a side from a reading that had one, so it
# was never withdrawn: once anything inside TRACK_MATCH kept being seen, the
# stale side was served for ever, obstacle_speed took its passing branch, and
# the STOP_RANGE stop never ran. On the synthetic wall the car held 4 m/s at
# 1.45 m and could not even reach the stuck recovery, because that needs the
# speed to be 0. So a body in plain sight that offers no way round for this
# long withdraws the side. It has to outlast the flicker the latch was built
# for (single ticks, and the pass dropped 24 times in trace14) while still
# leaving room to stop: 0.4 s at AVOID_SPEED is 1.6 m of travel, and braking
# at the vehicle's 20 m/s^2 adds 0.4 m, so a withdrawal starting at
# STOP_RANGE still stops the car about a metre short.
PASS_DROP = 0.4                   # s of "no way round" before the side is dropped
# Pedestrians. +15 s is the most expensive thing on the course, and the answer
# to one is always the brake - someone walking into the road walks into
# wherever we swerved to. The driving corridor is deliberately barely wider
# than the car, so it does not see them step off the kerb until far too late.
# This band is wider, is never offered as something to go round, and only ever
# caps the speed, so it cannot deadlock the way a stop can.
WATCH_HALF = 2.0                  # m either side of our line
WATCH_RANGE = 14.0                # m: only what is close enough to matter
WATCH_SPEED = 6.0                 # m/s cap while anything is in the band
# 55 was too weak to win the argument. Going round the yellow car the pass
# angle reached 0.35 rad - 19 units - while the lane error and curvature were
# together asking for 50 units of the other way, so the car tracked the road
# straight into it and the brake was the only thing left. 85 lets a committed
# pass actually move the car off the lane it is holding.
# Tried at 140 with the lane terms held down to 45% while passing, on the
# measurement that the pass term averaged 8.7 units against 30.3 of actual
# steering and lost the argument 40.4% of the time. It made everything worse:
# mean |error| 0.126 -> 0.327, the wheel reached full lock for the first time,
# the lap went 80.9 s -> 103.7 s, and the car passed closer, not wider
# (0.80 m -> 0.30 m). The lane term is what keeps the car on the road, and a
# pass that fights it trades a +5 s touch for a +10 s departure. Left at 85.
STEER_KA = 85.0                   # steering units per radian of pass angle
SAME_OBJECT = 1.0                 # m of range step that still reads as one body
# A return at 90 degrees and 1 m is a thing beside the car, not in front of
# it, and the corridor test alone counted it as an obstacle at zero range.
MIN_FORWARD = 0.8                 # m: closer than this it is already touching

# ---------------------------------------------------------------- lights
# Measured over the start-line wait in drive_log2 (lamp always 18x18 px at
# x=448): red H~0/179 at y=105, yellow H=20 at y=132, green H=67 at y=159.
# Red straddles the hue wrap, so it is counted as two bands, never averaged.
LAMP_ROW_MAX = 175                # lamps sit well above the horizon (~190)
LAMP_AREA = (60, 1200)            # real lamp measured 251 px^2
LAMP_ASPECT = (0.70, 1.40)
LAMP_FILL = 0.60                  # area / bbox area; a disc is ~0.785
LAMP_SAT_LO = (0, 110, 90)        # a lit lamp is strongly coloured
LAMP_SAT_HI = (180, 255, 255)
HOUSING_MAX_V = 95                # the lamp sits in a near-black housing
HOUSING_PAD = 6                   # px ring sampled around the blob
RED_BANDS = ((0, 10), (170, 180))
YELLOW_BAND = (15, 32)
GREEN_BAND = (55, 85)
LAUNCH_TIMEOUT = 25.0             # s: never deadlock if the lamp is unreadable
# Where to stop for a red. Holding the instant a red is read stops the car wherever
# it first sees the lamp, which in trace20 was 12.6 s of standstill and metres short
# of the line. The start frame is the reference for "at the line": sitting on the
# checkerboard at the start, the lamp measures 18x18 px (251 px^2) with its top at
# row 96. Ten-odd metres back, on the approach frames, it is 14-16 px (160-202 px^2)
# with its top at row 155-157. So the lamp rising up the frame is the distance gauge.
LAMP_FAR_ROW = 160                # lamp top here: still well short of the line
LAMP_STOP_ROW = 100               # lamp top here: at the line (start frame: 96)
LAMP_STOP_AREA = 240              # px^2 that also means at the line (start: 251)

TELEMETRY_PERIOD = 1.0            # seconds between status log lines
# Per-tick trace for tuning. Off unless ORDA_TRACE names a file, so the
# grading environment never writes anything: 1 Hz telemetry cannot tell a
# control oscillation from a jumpy measurement, and 20 Hz can.
TRACE_PATH = _os.environ.get('ORDA_TRACE')
