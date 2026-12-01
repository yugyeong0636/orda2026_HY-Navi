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
# Where in the drivable run to drive. 0.0 is its middle - the point furthest
# from both edges, which is what this used to do and what keeps the most room
# before the car could leave the carriageway, the only thing actually scored.
# 1.0 would be the left edge itself.
# The course turns left: measured over three laps the bend ticks run about
# three to one left over right, and the net turning of a lap is negative. So
# the inside of the bends is on the left, and sitting left of the middle
# shortens the path and widens the radius the car has to hold.
# The bias is a FRACTION of the distance from the middle to the left edge, so
# it scales itself with perspective and shrinks automatically when the run is
# cut short - by a shadow, a kerb or a stopped car on that side - which is
# exactly when the margin matters most.
LANE_BIAS = 0.0                   # 0 = middle of the road, 1 = its left edge
LANE_BIAS_MAX = 0.6               # never give up more than this of the margin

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
# Lowered with STEER_KC raised: turn in on what the far rows can already see
# rather than on an error that has had time to build, which is less lock for
# the same corner. It also widens the tolerance on being exactly centred -
# both lanes are road here, and paint is not scored, so a small lateral
# error is not worth chasing.
# It does not cost damping: with the plant gain of 0.0185 the natural
# frequency falls from 0.745 to 0.638 rad/s, and the same STEER_KD of 25
# then gives a slightly HIGHER damping ratio (0.31 -> 0.36).
# Raised 30 -> 40 on 2026-12-01, asked for as "steer harder to cut the error"
# and paired with ERROR_SLOW below. The premise checks out: being off centre
# is not scored (both lanes are road, paint is free), so the error is worth
# holding only as MARGIN against the one expensive event, a course departure
# at +10 s. Holding it with the wheel is free; holding it with the brake is
# what ERROR_SLOW was charging for.
# There is room for it. Measured over trace88/89 the wheel sat at a p95 of
# 74.8/75.0 out of 100 and reached full lock on 0.07%/0.00% of ticks, and P
# is a small part of that sum: at the p95 |error| of 0.477 and the 0.7 gain
# scale of 10 m/s, P contributes 10.0 units against 19.3 from the curvature
# feedforward and up to 21 from the integral. So this buys about +3.3 units
# of lock at the p95 error, not a new saturation problem.
# What it does buy is bandwidth: with the plant gain of 0.0185 the natural
# frequency goes 0.745 -> 0.860 rad/s, and the lag error through a bend falls
# with w_n^2.
# STEER_KD must come up with it or this is the 2026-11-29 weave again. The
# damping ratio is Kd*k/(2*w_n), so at Kp 40 the old Kd of 25 would give
# 0.269 against the 0.310 it gives now; 29 restores 0.312. The D term is then
# bounded by STEER_KD * DERIV_CLAMP = 43.5 units, still inside the 45 this
# loop has been run at.
STEER_KP = 40.0
STEER_KD = 29.0
# The command, not the corner, was hitting the 200 units/s rate limit: the
# Ki=8/Kc=45 run saturated 24% of the time even where |curvature| < 0.11, so
# slowing for bends would not have helped. Smoothing the target before the
# rate limiter cut saturation from 20% to 6% without shrinking the steering,
# which then bought room to raise the gains.
# 0.35 -> 0.6 on 2026-12-01, for a slow response to error that was noticed
# from outside the car and then found in the traces: the wheel lags the error
# by 0.20-0.25 s (peak cross-correlation, r 0.84-0.88), and raising STEER_KP
# from 30 to 40 did not move that lag by a single tick. Lag is not gain. At
# 20 Hz an EMA of alpha costs (1-alpha)/alpha * 0.05 s, so this term alone was
# 0.093 s of it; 0.6 makes it 0.033 s, buying back 0.06 s.
# The room is there now. This exists only to keep the target inside the
# 200 units/s limit, and it was set when the gains saturated that limit 20% of
# the time; measured over trace88/89/93/94/95 the wheel is rate-limited on
# 0.6-2.1% of ticks, so the target is nowhere near outrunning the wheel.
# What to watch: slew-limited ticks and wheel movement per tick. If the weave
# comes back it will show there first, and this is the term to put back.
STEER_TARGET_SMOOTH = 0.6
# The course is a loop, so there is almost always a steady curvature pulling
# the car off centre, and PD on a double integrator cannot remove a constant
# disturbance: the Kp25/Kd20 run held a median |error| of 0.674 (about 108 px)
# the whole way round. The integral term cancels that bias; it is clamped and
# reset on measurement loss so it cannot wind up.
# The integral steps by the 50 ms tick, not by the derivative window it used
# to borrow. Gain and clamp are scaled by that 0.25/0.05 = 5x so the term
# keeps exactly the authority it had: still at most 30 units of steering,
# reached after the same amount of accumulated error.
STEER_KI = 60.0
INTEGRAL_CLAMP = 0.5              # contributes at most 30 units
# Curvature feedforward. On the sharpest fifth of the Kp25/Kd20 run the median
# |error| was 0.969 - about 155 px wide of centre - while the wheel only
# reached 27.6 of the 100 available, so the car ran wide through every bend
# instead of turning into it. Steering on the curvature the far rows already
# report anticipates the bend rather than waiting for the error to build.
# Raised to turn in earlier. The far rows look 5-12 m ahead, so this is the
# term that can act before the error exists; leaning on it rather than on P
# is what lets the same corner be taken with less lock. The cost is that
# curvature is the noisier signal, which is why it has its own slower filter
# (CURVE_SMOOTH) - without that this raise would put the weave back.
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
TICK_PERIOD = 0.05                # s: the command rate the rules recommend
STEER_SLEW = 10.0                 # 200 units/s limit at 20 Hz -> 10 per tick
# One frame that disagrees with the last one is not news, it is the run
# selection flipping. Measured over three clean runs, the frame-to-frame
# change in the RAW measurement is 2 px at the median, 12 at p90, 33 at p99
# and 65 at p99.9 - and then two ticks in 4253 that moved 95 and 113 px, both
# with all 7 rows seen, so nothing else flagged them as bad.
# Above this threshold the reading is held back for up to ERROR_JUMP_FRAMES.
# If the change is real it survives that and is taken, a tenth of a second
# later; if it was the aim point jumping between pieces of asphalt, it is
# gone by then. 0.45 sits above p99.9, so ordinary motion never trips it.
ERROR_JUMP = 0.45                 # units of error (72 px) that read as a glitch
ERROR_JUMP_FRAMES = 2             # how many in a row may be held back
ERROR_SMOOTH = 0.4                # EMA time constant ~0.1 s, far below 6.6 s
# Curvature gets its own, slower filter. It is a difference of two noisy row
# averages, so it is noisier than the error it is made from, while the thing
# it measures - a bend - takes seconds to develop. Sharing ERROR_SMOOTH made
# STEER_KC the biggest single source of wheel movement on a straight:
# measured over the clean run, P moved the wheel 0.60 units a tick (std 2.6)
# and the curvature feedforward 1.64 (std 5.6), nearly three times as much.
# That is the weave you can see from outside the car. A deadband was tried
# instead and was worse, because the term then switches on and off around
# the threshold and the step is its own disturbance (see CURVE_DEADBAND).
# 0.15 is a ~0.33 s time constant: at 10 m/s that is 3.3 m of lag, well
# inside the 5-12 m the far rows are already looking at, so the bend is
# still anticipated rather than waited for.
CURVE_SMOOTH = 0.15
# Widened once the curvature term was quietened and the D term turned out to
# be what was left shaking the wheel. Measured on a straight: P contributed
# std 2.7 and 0.67 units of movement per tick, the curvature feedforward
# 5.8 / 1.17, and D 8.1 / 2.83 - peaking at 27 units of steering on a road
# that is straight. D is a difference of a noisy error over the window, so a
# longer window divides the same noise by more time.
# What D is for is damping the 6.6 s weave, and a window difference still
# measures that slope to 99% at 0.6 s (it would take about 1.6 s before the
# slow mode itself started to blur). So the noise falls by 45% per tick and
# the job D exists for is untouched.
# This no longer disturbs the integral: that steps by TICK_PERIOD now.
DERIV_WINDOW = 0.6                # s: long enough to see 0.15 Hz, short enough to lead
DERIV_CLAMP = 1.5
# Raised from 11.0 on the trace14 run's own numbers: the bend factor stayed
# under 0.3 for 74% of the lap and under 0.4 for 88%, mean |error| was 0.095
# against a clamp of 1.5, and the wheel touched +/-100 for one tick in 95 s -
# the loop was nowhere near its limits. Replaying the speed law below over that
# lap's recorded (error, curvature) lifts the mean lane speed 9.3 -> 11.6 m/s
# for a worst-corner cost of 3.8 -> 4.1 m/s.
# 19.44 m/s is the 70 km/h the qualifier needs; the cap is 22.22 (80 km/h).
# The rulebook sets no speed limit and carries no over-speed penalty - 80 km/h
# (22.22 m/s) is the VEHICLE's top speed, not a rule - so the old comment here
# claiming "the 70 km/h the qualifier needs" is not in the rulebook. The limit
# that matters is control, not the rules.
# 22.22 was TRIED, with BRAKE_TIME at 1.3 and GAIN_SCALE_MIN at 0.30 to keep
# their own constraints satisfied. It was worse at every speed, not just at
# the new top end - against the run it replaced, the lateral error's standard
# deviation went 0.258 -> 0.299 below 10 m/s, 0.179 -> 0.218 from 10-15, and
# 0.108 -> 0.156 above 15 - and lap 1 picked up a +5 s collision with the
# stopped vehicle. The modelled 4.5 s saving is worth less than one touch.
#
# The reason is worth keeping, because it kills the idea rather than just
# this attempt. The bend term is a FRACTION of BASE_SPEED, so raising the
# base raises the corner speed with it - about +13% at every bend factor,
# and +25% as measured (8.5 -> 10.6 m/s through the bends), because the car
# also arrives at them faster. That is where the error came from: median
# |error| through bends went 0.311 -> 0.348.
# Correcting for it does not help either. Scaling the bend term by the 1.19
# that holds the median corner at its old 12.4 m/s makes the lap SLOWER than
# it is now - 40.5 -> 41.6 s modelled - because the bend term is active
# almost everywhere, not just in corners (the car never once reaches
# BASE_SPEED over a lap), so the penalty costs more than the raise gains.
# So the speed on a straight is not the lever: this car's lap time is set by
# what it can hold through a corner, and that is a control problem.
#
# Tried a third time as a package, on the reasoning that the corners could be
# made holdable: BASE 21.0, CURVE_GAIN 0.25, ERROR_SLOW 0.5 for the speed,
# and STEER_KP 30 -> 22 with STEER_KC 70 -> 90 to turn in earlier on less
# lock. The model said lap 1 would go 40.4 -> 36.2 s. It went to 54.95 s,
# with 3 collisions and a recovery.
# The measurements say why, and it is a loop, not a one-off: the car DID go
# faster (mean 10.28 -> 11.71 m/s, corners 8.5 -> 10.8) and it DID hold the
# line slightly worse (median |error| 0.122 -> 0.160) - and that small loss
# of line put the driving corridor off the road far more often, from 23.4 s
# of the lap to 35.7 s. Every one of those is a brake. Going faster buys
# obstacle braking at a worse exchange rate than it buys distance.
# Any future attempt at speed has to improve line-holding FIRST and take the
# speed as the reward, not the other way round.
# One piece of that attempt is worth keeping for when that day comes. The
# steering half did what it was meant to: with STEER_KP at 22 and STEER_KC
# at 90 the mean lock through bends was unchanged (50.2 -> 49.8 units) while
# the number of ticks at full lock halved (14 -> 7). Turning in earlier on
# what the far rows already see, instead of later on an error that has had
# time to build, is a real improvement - it was simply not enough to pay for
# the speed that came with it.
# 21.0 after the 22.22 attempt above. The bend term being a fraction means
# this lifts the corners too, which is wanted this time - the pair of gain
# changes above exist to make that speed holdable. Modelled over the
# recorded laps: lap 1 about 40.4 s -> 36.2 s, corners 12.4 -> 16.2 m/s.
# 19.44 -> 22.22 on 2026-12-01, the vehicle's top speed, asked for and
# allowed: the rulebook sets no speed limit and no over-speed penalty.
# This is the fourth attempt at the number and the first with a reason the
# earlier three did not have. All of them ran on a loop whose wheel trailed
# the error by 0.20-0.25 s; STEER_TARGET_SMOOTH 0.6 took that to 0.15 s and
# |error| p95 from 0.470 to 0.369. On that loop the bend term has since been
# cut twice (ERROR_SLOW 0.8 -> 0.5 -> 0.4, CURVE_GAIN 0.4 -> 0.3) and the
# line held BOTH times - wheel movement per tick fell rather than rose. The
# failure logged above was line-holding, and line-holding is what changed.
# The gain of being faster is now measured, not hoped for: the pedestrian
# fires at 58.9-59.2 s, and runs that were past ~595 m by then did not meet
# it. Runs 108-110 cleared it at 620-654 m and all three came home clean.
# GAIN_SCALE_MIN must come down with this - see the note there.
#
# DRIVEN and KEPT, runs 111/112/113, on the user's call against the reading
# below. The numbers, so the next person decides with them rather than
# without: 65.11 s clean, then a DNF at 69.19 s with +5 s for the stopped
# VEHICLE at 56.9 s, then 70.82 s clean. Against runs 108/109/110 at 19.44,
# which were 65.45 / 70.22 / 70.76 and clean all three, the peak moved
# 65.45 -> 65.11 s - 0.34 s, inside the noise - and one run in three did not
# finish. Only the best run is submitted, so the variance costs an attempt
# rather than the score.
# What IS new, and is why this is no longer the same experiment: it did not
# fail on line. |error| p95 went 0.394 -> 0.366 and wheel movement per tick
# 1.91 -> 1.77, both BETTER, and the car genuinely used the speed (top 19.1
# -> 21.9 m/s). The first three attempts all failed by losing the line and
# this one did not; the lag fix did what was claimed for it.
# What is left is the stopped vehicle. Arriving at it faster is how three of
# the four attempts have ended, and it is now the only thing this costs.
# Fix that and the speed is free; until then expect a DNF in three.
BASE_SPEED = 22.22                # m/s on a straight (the vehicle's cap)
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
# Must stay at or below GAIN_REF_SPEED / BASE_SPEED, or the scaling stops
# working before the top of the speed range and the loop runs hotter than
# the speed its gains were fitted at - which is the weave they were fitted
# to kill. At BASE_SPEED 19.44 that ratio is 0.360.
# 0.30, tied to BASE_SPEED 22.22: the constraint is GAIN_SCALE_MIN <=
# GAIN_REF_SPEED / BASE_SPEED, and that ratio is 7.0 / 22.22 = 0.315. At
# 0.35 the scaling would stop before the top of the speed range and run the
# loop hotter than the speed its gains were fitted at - the weave they were
# fitted to kill. If BASE_SPEED ever goes back to 19.44, this goes to 0.35.
GAIN_SCALE_MIN = 0.30             # must be <= GAIN_REF_SPEED / BASE_SPEED (0.315)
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
# Measured over the clean 1:15 run: through bends the curvature part of the
# term had a median of 0.239 and the error part 0.191, together holding the
# lane speed to a median 12.4 m/s out of 19.44. The error part is the one
# that matters - a car already off line is the one that runs wide - so the
# curvature part is what gets cut to carry more speed through a corner.
# Cut again: carry the speed through the corner rather than braking for its
# curvature. What is left of the bend term is mostly the error part, which
# is the one that matters - a car already off line is the one that runs wide.
# Cut again, 0.4 -> 0.2, for the corner deceleration specifically. Measured
# over trace88 (75.009 s, 0 penalties) and trace89, splitting the bend term
# on the top quartile of |curvature|: in corners the curvature part was a
# median 0.177-0.186 and the error part 0.246-0.266, so curvature caused 40%
# of the corner braking and being off line 59%. Halving only the curvature
# half lifts the corner lane target from a median 12.5 to 13.9 m/s (mean
# 11.9 -> 13.4) and leaves the straights alone - BASE_SPEED is untouched and
# the term never saturates on either trace, before or after. The error part
# is deliberately left at ERROR_SLOW 0.8: a car already off line is the one
# that runs wide, and the record above says the brake that matters is the
# one for a lost line, not the one for the corner's shape.
# DRIVEN, three runs (trace90/91/92, 2026-12-01), against the two runs the
# measurement came from (trace88/89). It does what it was asked to do and
# buys nothing:
#   corner speed (|curv| >= 0.35)   8.71, 8.25  ->  9.23, 8.36 m/s
#   |error| median                  0.129, 0.136 -> 0.171, 0.175, 0.161
#   wheel movement per tick         1.98, 2.04  ->  2.08, 1.78, 2.08
#   |wheel| p95                     74.8, 75.0  ->  82.0, 82.2, 78.4
#   ticks at +/-100 lock            0.07%, 0.00% -> 1.34%, 0.82%, 0.13%
#   lap 1                           41.098, 40.163 -> 41.689, 40.060, 40.181
# Lap 1 is the clean comparison (lap 2 carries the stochastic pedestrian or
# stopped vehicle): mean 40.63 -> 40.64 s, i.e. no change at all. Totals were
# 75.009/90.571 against 74.909/90.659/90.319, all three of the new runs' lap
# 2 events being obstacle penalties, not line failures.
# So the corner braking IS lower and the car IS faster through corners, and
# the lap time does not move, because the error part of the same sum takes
# the gain straight back: running 0.5-1.0 m/s faster through a bend put
# |error| up 22%, and ERROR_SLOW brakes for exactly that. The weave did NOT
# come back - wheel movement per tick is flat within noise - so this is
# running wider, not oscillating, which is the BASE_SPEED mechanism again one
# loop further in. It also SPENT the steering budget to do it: |wheel| p95
# went 75 -> 82 and the ticks at full lock went from 0.07% to 1.34%, so the
# wider line was being fought, not accepted.
# Fifth time an offline gain has come to nothing in closed loop here. If the
# corner is to be taken faster, the line has to hold first.
# REVERTED to 0.4 on that evidence, 2026-12-01. The 0.2 experiment and its
# numbers are kept above so it is not retried blind.
# 0.4 -> 0.3, same day, and the reason the 0.2 result does not forbid it:
# that attempt ran BEFORE the lag fix, on a loop whose wheel trailed the
# error by 0.20-0.25 s. STEER_TARGET_SMOOTH 0.6 took that to 0.15 s and
# |error| p95 from 0.470 to 0.369, so the line can now pay for speed that
# it could not pay for then - which ERROR_SLOW 0.5 then demonstrated.
# It also has to move for ERROR_SLOW to reach 0.4: the invariant is
# ERROR_SLOW > CURVE_GAIN, and it is kept rather than argued away.
CURVE_GAIN = 0.3
# Halved: the carriageway is two lanes and crossing paint is not scored, so
# being off the exact middle is not the emergency this treated it as. It
# still slows for a large error, just not for the ordinary wander of running
# wide of centre through a bend.
# Halved again, 0.8 -> 0.4, on 2026-12-01, and this time in the right
# order. The 0.2 CURVE_GAIN attempt above failed because it took speed
# first and paid for it in line; here the line was improved first and the
# speed is the reward. STEER_KP 40 / STEER_KD 29 and STEER_TARGET_SMOOTH
# 0.6 cut |error| p95 from 0.470 to 0.369 and the median from 0.133 to
# 0.118 over trace96/97/98, so the same ERROR_SLOW was already braking
# less; this spends the rest of that margin.
# Replayed over those three traces the lane target goes, median 13.02 ->
# 14.36 m/s through the top quartile of |curvature| and 16.64 -> 17.23
# overall, with the bend term never reaching 1.0 at any value tried.
# The rulebook is what allows it: both lanes are road and crossing paint
# scores nothing, so |error| is worth braking for only as margin against
# a course departure (+10 s), not as an error in itself.
# 0.4 was tried first and is NOT available: it equals CURVE_GAIN, and
# test_being_off_line_still_slows_us_more_than_curvature_alone requires
# ERROR_SLOW > CURVE_GAIN. That invariant is the same reasoning as this
# change - a car already off line is the one that leaves the course - so
# it binds here rather than being argued away. 0.5 keeps it and gives
# 14.36 against 0.4's 14.81, most of the gain.
# DRIVEN, runs 105/106/107 against 102/103/104 on the same steering, and it
# is the first speed change here that has ever paid:
#   clean total        74.840 -> 70.894 s      clean lap 2  33.398 -> 30.219
#   lap 1 mean         40.72  -> 40.52 s       mean speed   10.05 -> 10.31
#   corner speed        8.80  ->  9.46 m/s
#   |error| median     0.138, 0.143, 0.155 -> 0.140, 0.123, 0.119
#   wheel per tick     2.31, 2.18, 2.14    -> 2.20, 1.87, 2.13
# The line did NOT degrade - the opposite of the CURVE_GAIN 0.2 attempt
# above, where the speed came first and |error| rose 22% and took the
# gain back. The order is the whole difference. Run 105 is the outlier
# and is not a counter-example: it drew the pedestrian twice (+30 s) and
# its lap 1 of 55.6 s is that event, not the tuning.
# 0.5 -> 0.4 with CURVE_GAIN 0.4 -> 0.3, asked for as more speed, and the
# rulebook allows it: no speed limit, no over-speed penalty.
# There is a measured target behind it. The pedestrian fires at 58.9-59.2 s
# in eight of the runs here, so what decides a +15 s is where the car is at
# that moment. Integrating the traces to t=59: the runs that were hit got
# 582-595 m, the clean ones 587-613 m, and the only run clear of the
# overlap is 106 at 612.6 m. Being reliably past wants about 4% more
# distance by then - mean speed 10.0 -> 10.4 m/s. Not a cure: pedestrians
# also fire at 19.0, 41.6 and 76.6 s, so this moves where the car is when
# one appears rather than removing the hazard.
# Replayed over trace105/106/107 the pair takes the corner lane target from
# a median 14.05 to 15.27 m/s and the overall mean 16.60 to 17.21, with the
# bend term still never reaching 1.0.
# DRIVEN, runs 108/109/110, and it is the best result this course has had:
#   65.45 / 70.22 / 70.76 s, 0 penalties and 0 recoveries on ALL THREE
#   against 70.89 / 89.47 / 105.10 at ERROR_SLOW 0.5
#   mean speed   10.3 -> 10.96 m/s     corner  9.46 -> 10.38
#   |error| med  0.127 -> 0.139        p95     0.400 -> 0.394
#   wheel/tick   2.07 -> 1.91          slew    2.07% -> 1.24%
# The line held - wheel movement per tick went DOWN, so there is no weave
# being paid for here - and the distance-at-59 s prediction came true: 653.6,
# 619.9 and 627.9 m against a hit/clean boundary around 590-595, and not one
# of the three met the pedestrian.
ERROR_SLOW = 0.4                  # weight on |error| in the same bend term
# Rows lost means the drivable run broke up - a kerb, a narrowing, or
# something standing in the road - and the camera reports it before the LiDAR
# corridor does. It was put in to catch the cone gate; the rulebook makes that
# section optional and we take the turning section instead, so what it is
# worth now is insurance against the one expensive penalty: leaving the course
# costs +10 s per recovery, against +3 s for a cone. Halved accordingly.
ROWS_SLOW = 0.8                   # bend added per unit fraction of rows lost
BLIND_SPEED = 1.5                 # m/s when no road run is found at all

# ------------------------------------------------- painted bands (xwalk)
# A band of paint laid ACROSS the carriageway: the zebra crossing, and the
# checker at the start/finish gantry. Both defeat the steering for the same
# reason - the aim point is the middle of the road-coloured run, and a band
# of paint moves that middle somewhere new on every frame while the LiDAR,
# which sees flat paint not at all, reports the corridor clear.
# Found by measurement, not by guess. Over eight traces the wheel swings at
# 33.5-37.0 s of the drive in six of them - the same place each lap - with
# clearance at infinity and all 7 scan rows seen: not an obstacle, and not a
# lost measurement, so it can only be what the rows are looking AT.
# Both bands sit on straight road, so there is nothing for the wheel to do
# there, and the pedestrian stands ON the crossing - which makes swerving
# round it exactly the wrong move. Hence: hold the wheel, drop the pass
# angle, and let the ordinary obstacle braking do the rest.
# The detector is a strip down the middle of the carriageway. Paint is
# bright and barely coloured; asphalt is neither. Measured on four frames of
# the two bands against 1166 recorded frames:
#   paint pixels   V 158-255, S 22-70        grass/kerb  V 136, S 86-88
# so V > 150 with S < 75 separates them. The asphalt gate is what stops the
# cone field and the red-and-white barrier firing it: on the real bands the
# strip is 63-85% road-coloured, on those two 31-43%.
XWALK_ROW_LO = 215                # below the skyline; the horizon is row 178
XWALK_ROW_HI = 356                # above the bonnet
XWALK_X_LO, XWALK_X_HI = 0.34, 0.66   # centre of the carriageway only
XWALK_MIN_V = 150                 # paint is bright
XWALK_MAX_S = 75                  # and barely coloured
XWALK_FRAC = 0.35                 # of the strip's width, on one row
XWALK_RUN = 8                     # rows that must agree; the furthest
                                  # approach frame that matters scores 11
XWALK_MIN_ROAD = 0.55             # the strip must still be mostly asphalt
#
# DRIVEN AND WITHDRAWN, 2026-12-01. Acting on this - holding the wheel,
# releasing the pass angle and capping the speed across a band - was tried
# on runs 99/100/101 and was a disaster: 156.6 s with +70 s and 5 recoveries,
# then a DNF at 201.6 s with +55 s and 4 recoveries, against a 75-90 s
# baseline.
# The detector is why, and the traces say it plainly. With a 1.5 s hold the
# node was on-band for 21.4% and 13.9% of the two drives, and fired six and
# five times a drive where two laps hold at most four bands. Worse, the
# episodes are not where the bands are: trace99 froze the wheel at -39 units
# for 2 s from 13.9 s, trace100 at +34 for 2.2 s from 40.6 s. 'The band is on
# a straight so the wheel has nothing to do' is true of the band and false of
# wherever else this fires, and there it holds full lock through a corner.
# The validation was the mistake, not just the numbers. The 9.8% firing rate
# over the 1166 recorded frames was read as a false-positive rate, but those
# recordings sit mostly around the gantry: the positives were checked by eye
# and the negatives never were. A detector that will steer the car has to be
# scored against a whole lap, which is what the trace's `band` column is now
# for - it is written every tick and acted on by nothing.
# What survives: painted_band() and this column. What does not: XWALK_HOLD
# and XWALK_SPEED, both removed with the code that used them.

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
# An arc was tried here and measured worse, so it is not worth a second go
# without a better curvature signal. The reasoning was sound: a ray moves
# sideways in proportion to range and a road with its square, so against the
# course's 42 m bends the ray swung 1.54 m at 10 m where the road had moved
# 1.19, and 3.84 m at 25 m where the road had moved 7.44. Replacing it with
# offset = 0.035 * curv * range^2 made the brake-only detections WORSE -
# 8.8 s -> 9.8 s inside BRAKE_RANGE, 31 m -> 36 m of travel given up - with
# no change in lap time. The curvature here is a difference of two camera
# row errors, not 1/R, and it does not survive being multiplied by range
# squared: it over-swings some bends and under-swings others.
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
# The ramp is linear in distance, so following it costs a deceleration of
# v^2 / (BRAKE_RANGE - STOP_RANGE), against the vehicle's 20 m/s^2. At this
# range that is 13.4 m/s^2 - a third of the braking still in hand. Shortening
# it to 1.3 was tried together with the higher top speed and the pair cost a
# collision; a ramp that needs most of the available braking leaves nothing
# for the moment the obstacle is read late.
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

# How long the pass angle takes to fall away once the obstacle is gone.
#
# It used to go to zero in ONE tick, and that is a step the wheel cannot
# follow. Measured in trace80 at race-clock 15.05 s: an obstacle cleared
# (1.3 -> 26.3 m), the pass angle vanished, and the steering then sat on the
# STEER_SLEW rate limit for SIXTEEN consecutive ticks, +10.0 every tick, from
# -70.7 to +99.3. That 0.8 s sweep from one lock to the other is what the
# weaving looks like from outside, and the next obstacle arrives before it
# has settled: over 13-27 s the error never stops swinging between -0.6 and
# +0.5. That window is 18% of the lap and 23% of its lost time.
#
# Size: at the release the term was scale * STEER_KA * atan2(1.8, 2.0)
# = 1.30 * 85 * 0.733 = about 81 units. Shedding 81 units at the 10-per-tick
# limit needs 8.1 ticks on its own, and the genuine return to the lane - the
# car really is 0.745 off line by then - needs budget at the same time. 0.6 s
# is 12 ticks, so the release asks about 6.8 units a tick and leaves the rest
# for the correction underneath.
#
# This changes only how a pass ENDS. Engaging one is untouched.
#
# A FIXED 0.6 s was the first version, and trace81 showed where it is wrong.
# The angle a pass asks for is atan2(lateral, clearance), so it grows as the
# obstacle gets closer - and how close we get varies hugely over a lap:
#
#     23.9 m -> 0.066 rad ->  7.3 units      quiet, wheel 2.40 a tick
#      7.7 m -> 0.245 rad -> 27.1 units
#      3.6 m -> 0.507 rad -> 56.0 units      wheel 5.04, 10 ticks pinned
#
# Shedding 56 units over a fixed 0.6 s asks 4.7 a tick, and the genuine
# return to the lane wants the rest of the 10 - so the pair still saturated
# at the closest encounter even after the ramp went in. Eight times the angle
# cannot have the same number of seconds.
#
# Worth saying plainly, because it was the obvious guess and it is wrong:
# this is NOT the camera struggling in shadow. The worst encounter of the lap
# had PERFECT recognition - all 7 scan rows on every tick, jitter mid-pack.
# What predicts a rough pass is how close the obstacle gets, which is
# geometry, not perception.
#
# So bound the RATE instead. The release may spend about a third of
# STEER_SLEW (200 units/s), leaving the rest for the correction underneath.
# Computed at the gain ceiling, so a release is never shorter than the speed
# at the time would justify.
PASS_RELEASE_RATE = 65.0          # steering units a second the pass may move
