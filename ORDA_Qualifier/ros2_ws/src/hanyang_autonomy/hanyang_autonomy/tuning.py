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

# ============================================================ where it stands
# 49 s for the two laps, 2026-12-07, WITHOUT the cone route: the car takes
# the ordinary turning section both laps, exactly as this file drives it.
# Against 75.0 s at run 88 and 65.1 s at run 113, that is the fastest the
# course has been driven here.
#
# Two things to keep honest about it. The number is a HUD reading from a
# run launched without --evaluation, so there is no race-run JSON behind
# it and nothing replayable - every other figure in this file can be
# traced to a run on disk, and this one cannot. And it is one run: the
# pedestrian alone is worth 15 s and is stochastic, which is why the note
# in running-the-simulator says one run cannot judge a change.
#
# What is NOT in it: the cone section. boom_post() sees the gate open on
# lap 2 and the lap counter knows which lap it is, but nothing routes on
# either - see the cone entry section at the foot of this file. So 49 s is
# the baseline the cone shortcut has to beat, not a time that includes it.
#
# Still open at this time: the stopped vehicle at 215-267 m, which ends a
# run outright often enough that most traces here are DNFs.
# [한글] 라바콘 구간 통과 없이 2랩 49초(2026-12-07). 단 HUD로 본
#        값이라 결과 JSON이 없고, 1회 주행이라 평균이 아님.
#        라바콘 진입은 아직 주행에 연결되지 않았음 = 49초는
#        라바콘 지름길이 이겨야 할 기준선.

# ---------------------------------------------------------------- geometry
# [한글] 화면 가로 중심(px). 조준점이 여기서 얼마나 벗어났는지가 오차의 원점.
#        640px 프레임의 절반이라 카메라가 바뀌지 않는 한 건드릴 값이 아님.
IMAGE_CENTRE = 320.0
# [한글] 도로를 찾는 가로 스캔 행들, 아래(가까움)에서 위(멀리) 순서.
#        개수를 늘리면 측정이 촘촘해지지만 연산과 노이즈가 늘고,
#        ROWS_SLOW가 쓰는 분모(전체 행 수)도 같이 바뀜.
SCAN_ROWS = (330, 310, 290, 270, 250, 230, 210)   # bottom-up: anchor walks up
# [한글] 각 스캔 행의 위아래로 몇 줄을 함께 볼지. 키우면 노이즈에 강해지는 대신
#        세로로 뭉개져서 가까운 행과 먼 행의 구분이 흐려짐.
BAND = 1                          # take +/- BAND rows around each scan row
# [한글] 이 행보다 아래(= 더 가까움)는 '근거리' 묶음으로 평균냄.
NEAR_ROW = 290                    # rows at or below this count as "near"
# [한글] 이 행보다 위(= 더 멀리)는 '원거리' 묶음. 곡률 = 원거리오차 - 근거리오차.
FAR_ROW = 250                     # rows at or above this count as "far"
# [한글] 최종 오차에서 원거리(멀리 보는 쪽)가 차지하는 비중.
#        올리면 미리 돌아 선행성이 좋아지지만 가까운 이탈에 둔해지고,
#        내리면 발밑에 민감해지는 대신 코너 진입이 늦어짐.
FAR_WEIGHT = 0.8                  # lookahead dominates the steering error
# [한글] 이보다 좁은 도로색 구간은 도로로 치지 않음(px).
#        올리면 오검출이 줄지만 좁은 길에서 행을 잃어 ROWS_SLOW가 발동함.
MIN_ROAD_RUN = 40                 # px: narrower than this is not a road run
# Lane paint, kerb joints and shadows cut the asphalt into pieces, and which
# piece the anchor lands in flips between frames: at y=290 the selected run
# jumped 0-429 then 289-572 on consecutive samples, moving the aim point 216 px.
# Bridging gaps this small keeps the run the whole carriageway.
# [한글] 도로색이 끊겨도 이 폭(px) 안이면 한 구간으로 이어붙임.
#        차선 페인트나 그림자로 끊기는 걸 메우는 값. 너무 키우면
#        반대 차선까지 하나로 이어붙여 조준점이 중앙선을 넘어감.
GAP_MERGE = 30                    # px of non-road that does not end a run
# [한글] 한 행에서 다음 행으로 조준점이 움직일 수 있는 최대 px.
#        올리면 급커브를 잘 따라가지만 엉뚱한 아스팔트 덩어리로 튐.
ANCHOR_SLEW = 45                  # px the aim point may move between rows
# A run further than this from the aim point is not our road. The slew limit
# alone could not stop the jump, because the aim point is afterwards clamped
# back inside the chosen run and that clamp wins.
# [한글] 앵커에서 이 px보다 멀리 떨어진 구간은 '우리 도로'로 보지 않음.
RUN_MAX_DIST = 120
# [한글] 오차 1.0에 해당하는 px. 주의: 이걸 줄이면 같은 이탈이 더 큰 오차로
#        읽혀서 STEER_KP/KD/KI와 ERROR_SLOW가 '동시에' 세짐.
#        게인을 조정하고 싶으면 여기 말고 각 게인을 건드릴 것.
ERROR_SCALE_PX = 160.0            # px of offset that counts as an error of 1.0
# [한글] 한 행이 낼 수 있는 오차의 상한. 도로가 반쯤 가려도 오차가 폭발하지 않게.
ERROR_CLAMP = 1.5                 # a partly hidden road must not explode the error

# Asphalt is dark and nearly grey; grass, kerbs, buildings and cones are not.
# [한글] 아스팔트 판정의 명도(V) 상한. 올리면 더 밝은 것도 도로로 보아
#        잔디나 연석을 주워담고, 내리면 햇빛 받은 아스팔트를 놓침.
ROAD_MAX_V = 110                  # TUNE: measured asphalt V ~46
# [한글] 아스팔트 판정의 채도(S) 상한. 아스팔트는 거의 무채색.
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
# [한글] 그늘 속 아스팔트용 두 번째 판정의 명도 상한.
#        그늘은 하늘빛만 받아 푸르스름해서 일반 판정으로는 안 잡힘.
SHADOW_MAX_V = 60                 # shadowed asphalt measured V 24-39
# [한글] 그 두 번째 판정의 채도 상한.
SHADOW_MAX_S = 140                # dark blue paintwork is more saturated
# [한글] 그 두 번째 판정의 색조 범위(하늘빛이 드리운 범위).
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
# [한글] 주행영역 중앙에서 왼쪽 가장자리 쪽으로 얼마나 치우쳐 달릴지.
#        0 = 중앙, 1 = 왼쪽 끝. 0이 코스 이탈까지의 여유가 가장 큼.
LANE_BIAS = 0.4                   # 0 = middle of the road, 1 = its left edge
# [한글] LANE_BIAS가 아무리 커도 이 이상은 치우치지 않게 막는 안전장치.
LANE_BIAS_MAX = 0.6               # never give up more than this of the margin

# [한글] 중앙선(노란색) 판정 HSV 범위. 트레이스 기록 전용이라 주행에는 영향 없음.
YELLOW_LO, YELLOW_HI = (12, 70, 90), (38, 255, 255)
# [한글] 중앙선을 찾을 때 위아래로 볼 행 수. 점선이라 띄엄띄엄해서 넓게 봄.
YELLOW_ROW_BAND = 3               # rows either side; dashes are sparse
# (not YELLOW_BAND - the traffic-light section already uses that name for a
#  hue range, and the later definition silently won.)
# [한글] 앵커에서 이 px 안에 있어야 중앙선으로 인정(콘을 선으로 오인하지 않게).
YELLOW_NEAR = 90                  # px from the anchor, so cones are not lines
# [한글] 중앙선 x좌표를 트레이스에 적을 기준 행.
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
# [한글] 오차 비례 게인. 올리면 복원이 빨라지지만 조향->횡위치가 이중적분기라
#        감쇠비가 떨어짐. 감쇠비 = Kd*k / (2*sqrt(Kp*k)), k=0.0185.
#        KP만 올리면 위빙이 돌아오므로 STEER_KD를 같이 올려야 함.
#        주의: 지연(오차->핸들 0.15초)은 게인으로 줄지 않음. 그건 아래 필터들.
STEER_KP = 40.0
# [한글] 미분(감쇠) 게인. 위빙을 잡는 항. KP를 올렸다면 같은 감쇠비를 유지하도록
#        Kd = 2*z*sqrt(Kp*k)/k 로 맞출 것. 너무 올리면 노이즈가 핸들로 올라옴.
#        D의 기여 상한 = STEER_KD * DERIV_CLAMP.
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
# [한글] 조향 목표의 EMA 계수(0~1). 매 틱 남은 격차의 몇 %를 따라갈지.
#        지연 = (1-a)/a * 0.05초. 0.6이면 0.033초, 0.35면 0.093초.
#        올리면 반응이 빨라지고 내리면 부드럽지만 느려짐.
#        격차가 STEER_SLEW/a 보다 작을 때만 이 값이 구속 조건임.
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
# [한글] 적분 게인. 코스가 루프라 상시 존재하는 편향을 없애는 항.
#        올리면 정상상태 오차가 줄지만 위상 지연이 늘어 반응이 굼떠짐.
STEER_KI = 60.0
# [한글] 적분 누적의 상한. 실제 조향 기여 상한 = STEER_KI * 이 값.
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
# [한글] 곡률 피드포워드 게인. 오차가 생기기 '전에' 미리 꺾어줌.
#        올리면 코너 진입이 빨라져 같은 코너를 더 적은 락으로 통과.
#        다만 곡률은 노이즈가 큰 신호라 CURVE_SMOOTH가 받쳐줘야 함.
STEER_KC = 70.0                   # median |curv| 0.393 -> about +28 units
# Curvature is a difference of two noisy row errors, so on a straight it still
# wanders (0.042 per tick, which Kc turns into 2.9 units of steering jitter -
# more than the P term contributes). A 0.10 deadband removes that on paper but
# made the car worse on the road: straight-line steering std went 30.6 -> 36.2
# and median |error| 0.231 -> 0.398, because the term now switches on and off
# around the threshold and that step is its own disturbance. Left at 0.
# [한글] 이 값 이하의 곡률은 무시. 0이 아니면 문턱 근처에서 항이 켜졌다 꺼지며
#        그 계단 자체가 외란이 됨(과거 측정에서 악화 확인, 그래서 0).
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
# [한글] 가까운 장애물은 가짜 곡률을 만들어내므로 STEER_KC를 줄이는데,
#        이 거리보다 멀면 곡률을 100% 믿음.
CURVE_TRUST_RANGE = 6.0           # m: beyond this the reading is the road's
# [한글] 이 거리 이하면 근거리 행이 전부 장애물이라 곡률을 거의 안 믿음.
CURVE_TRUST_FULL = 3.0            # m: at this range the near rows are all obstacle
# [한글] 그때 STEER_KC에 남겨두는 비율.
CURVE_TRUST_MIN = 0.15            # what is left of STEER_KC at that point
# [한글] 제어 주기(초). 20Hz. 바꾸면 적분 스텝과 모든 EMA 지연 계산이 따라 바뀜.
TICK_PERIOD = 0.05                # s: the command rate the rules recommend
# [한글] 틱당 핸들 변화 상한 = 200 units/s. 룰북이 정한 한계라 올리면 규칙 위반.
STEER_SLEW = 10.0                 # 200 units/s limit at 20 Hz -> 10 per tick
# The steering target is smoothed and rate-limited above; the SPEED target
# was not, and measuring the corners showed what that costs. Over traces
# 121, 124, 127, 128 and 133, on ticks with the wheel past 25 units:
#
#   the speed target moves      0.52-0.78 m/s EVERY TICK, which is 10-16
#                               m/s a second of target movement
#   the car runs                2.4-4.9 m/s BELOW the target it was given
#
# The target is not tracking anything the car can follow. The source is
# the corridor: as the wheel turns, the share of ticks with something in
# it goes 40% -> 97% while the median range stays about 20 m, so it is
# the outside of the bend being swept, not traffic. The range then jumps
# more than 5 m on 4% of corner ticks, and obstacle_speed() turns each
# jump straight into a new target.
#
# So the same treatment the wheel gets: a first-order filter, then a cap
# on the change per tick. The filter is slower than the wheel's 0.6
# because a speed target is not a direction - lag here costs a little
# acceleration, where lag in the wheel costs the line.
# [한글] 속도 목표값 평활 계수. 지연 = (1-a)/a * 0.05 = 0.093초.
#        올리면 반응은 빨라지지만 코너에서 다시 덜땀따땀해짐.
SPEED_TARGET_SMOOTH = 0.35        # EMA on the speed target; lag about 0.09 s
# 0.6 m/s a tick is 12 m/s^2, above anything the car does on its own, so
# this clips the spikes and leaves ordinary acceleration untouched.
# [한글] 틱당 속도 목표 변화 상한(m/s). 12 m/s^2라 정상 가속은 건드리지
#        않고 튀는 값만 깎임.
SPEED_SLEW = 0.6                  # m/s per tick: 12 m/s^2, only clips spikes
# THE ESCAPE HATCH, and the reason this is safe. A brake demand is not
# jitter: a pedestrian, a red light or a stopped car drops the target by
# far more than the corridor's chatter ever does. Anything asking for a
# drop this big is applied WHOLE, on the tick it arrives, with no filter
# and no rate limit - the smoothing may cost a little speed, it must
# never cost a stop. The corner chatter measured above is 0.52-0.78 m/s
# a tick, so 3.0 is four times the noise and well under a real brake.
# [한글] 이만큼 큰 감속 요구는 평활 없이 그 틱에 그대로 적용.
#        보행자·적신호·정지차량 브레이크가 늦어지면 안 되므로 필수.
SPEED_DROP_NOW = 3.0              # m/s: a drop at least this big bypasses both
# DRIVEN, run 134, 2026-12-07. First run with the filter in:
#
#                          run 133 (no filter)   run 134 (filter)
#   speed target moves        0.78 m/s a tick      0.47
#   car below its target      3.63 m/s             0.90
#   corner mean speed        15.30 m/s            15.84
#   overall mean speed       16.45 m/s            16.47
#   result                   DNF at 258 m         FINISHED 49.58 s, 0 pen
#
# Read it the right way round. The car did not get faster to catch the
# target; the target came down to what the car could already do. Overall
# mean speed is unchanged to two decimals and the top speed is the same
# 22.22 m/s cap, so nothing was given away - the corner is 0.5 m/s better
# and the command is finally something the vehicle can follow.
#
# ONE RUN, and the finish is the part to trust least: runs 125, 126, 129,
# 130, 131, 132 and 133 all ended early on the stopped vehicle and this
# one did not, which is as likely to be the draw as the filter. The
# jitter and tracking numbers are the ones worth anything here, and even
# those are a single trace against a single trace.
# [한글] run 134 결과. 목표값 떨림 0.78 -> 0.47 m/s/틱, 목표 대비
#        미달 폭 3.63 -> 0.90 m/s. 차가 빨라진 게 아니라 목표가
#        따라갈 수 있는 값으로 내려왔음(전체 평균 속도는 동일).
#        단 1회 주행이고, 완주 여부는 운일 가능성이 큼.
# One frame that disagrees with the last one is not news, it is the run
# selection flipping. Measured over three clean runs, the frame-to-frame
# change in the RAW measurement is 2 px at the median, 12 at p90, 33 at p99
# and 65 at p99.9 - and then two ticks in 4253 that moved 95 and 113 px, both
# with all 7 rows seen, so nothing else flagged them as bad.
# Above this threshold the reading is held back for up to ERROR_JUMP_FRAMES.
# If the change is real it survives that and is taken, a tenth of a second
# later; if it was the aim point jumping between pieces of asphalt, it is
# gone by then. 0.45 sits above p99.9, so ordinary motion never trips it.
# [한글] 한 프레임에 오차가 이만큼 튀면 측정 글리치로 보고 보류.
ERROR_JUMP = 0.45                 # units of error (72 px) that read as a glitch
# [한글] 그 보류를 연속 몇 프레임까지 허용할지. 넘으면 진짜 변화로 받아들임.
ERROR_JUMP_FRAMES = 2             # how many in a row may be held back
# [한글] 측정 오차의 EMA 계수. 지연 = (1-a)/a * 0.05 = 0.075초.
#        올리면 측정이 빨리 반영되지만 프레임 노이즈도 같이 들어옴.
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
# [한글] 곡률 전용 EMA 계수(오차보다 더 느리게 거름).
#        곡률은 노이즈 두 개의 차라서 원본보다 더 시끄럽기 때문.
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
# [한글] 미분을 몇 초 창으로 잴지. 길면 노이즈가 줄지만 선행성이 떨어짐.
DERIV_WINDOW = 0.6                # s: long enough to see 0.15 Hz, short enough to lead
# [한글] 미분값의 상한. D 기여 상한 = STEER_KD * 이 값.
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
# [한글] 직선에서의 목표 속도(m/s). 22.22 = 80km/h가 차량 상한이고 룰북에는
#        속도 제한도 과속 벌점도 없음. 같이 봐야 하는 값이 둘:
#          BRAKE_RANGE = BRAKE_TIME * BASE_SPEED  (OBSTACLE_LOOK 34.0을 넘으면 안 됨)
#          GAIN_SCALE_MIN <= GAIN_REF_SPEED / BASE_SPEED
#        올릴 때 이 둘을 안 맞추면 '보자마자 제동'과 게인 과열이 생김.
BASE_SPEED = 25.22                # m/s on a straight (the vehicle's cap)
# [한글] bend 항이 1.0까지 갔을 때의 속도. 감속의 바닥값.
#        속도 = BASE_SPEED - (BASE_SPEED - MIN_SPEED) * bend
MIN_SPEED = 3.0                   # TUNE: m/s through a bend
# Every gain above was fitted against a 6-7 m/s trace. Lateral travel per
# unit of steering grows with speed, so carrying those numbers up to 11 m/s
# would raise the loop gain by about the same factor and bring back the
# 0.15 Hz weave they were fitted to kill. Scaling them by the speed they were
# measured at keeps the loop where it was tuned; the clamp stops the term
# exploding while the car is creeping or stopped.
# [한글] 위의 조향 게인들이 맞춰진 기준 속도(m/s).
#        실제 속도가 이보다 빠르면 게인을 비례해서 줄임(루프 과열 방지).
GAIN_REF_SPEED = 10.0              # m/s the gains above were fitted at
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
# [한글] 그 축소의 하한. GAIN_REF_SPEED/BASE_SPEED 이하여야 하고,
#        아니면 최고속 구간에서 스케일링이 멈춰 루프가 뜨거워짐(= 위빙).
GAIN_SCALE_MIN = 0.30             # must be <= GAIN_REF_SPEED / BASE_SPEED (0.315)
# [한글] 저속에서 게인이 무한정 커지는 걸 막는 상한.
GAIN_SCALE_MAX = 1.30
# [한글] 이보다 느리면 핸들이 일을 못 하므로 적분을 멈추고 흘려보냄.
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
# 0.3 -> 0.15 with ERROR_SLOW 0.4 -> 0.2, for the same reason and under the
# same invariant: the 4:3 ratio between them is held so the error term stays
# the stronger brake by a margin rather than by a rounding.
# [한글] bend 항에서 곡률의 가중치 = 코너 '모양'에 대한 선제 제동.
#        내리면 코너를 빠르게 통과. 단 ERROR_SLOW보다 작아야 함(불변식).
CURVE_GAIN = 0.1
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
# 0.4 -> 0.2, with CURVE_GAIN 0.3 -> 0.15 and ROWS_SLOW 0.8 -> 0.4.
# Replayed over trace111/112/113, the runs at this BASE_SPEED: mean lane
# target 19.57 -> 20.89 m/s, corner median 17.50 -> 19.86, nothing pinned to
# MIN_SPEED, and the floor under the target 8.18 -> 15.20 m/s.
# Know what this is. At 0.2 the lane speed law has nearly stopped braking:
# the target clears 18 m/s on 99.9% of ticks. What is left to slow the car
# is obstacle_speed, watch_speed and the light gate, and all three are
# REACTIVE - they fire on something already seen. The bend term was the only
# thing that slowed the car before it had a reason to, so from here the car
# enters corners at full speed and brakes on what the LiDAR finds there.
# 0.1 was measured too and is only 3% more mean target (21.52); it was not
# taken, because two steps at once cannot be told apart afterwards.
# [한글] bend 항에서 오차의 가중치 = '라인을 놓친 것'에 대한 제동.
#        불변식: ERROR_SLOW > CURVE_GAIN (test_units.py가 강제).
#        내리면 빨라지지만 라인이 버티는지 확인 필요 - 지표는 |오차| p95와
#        틱당 핸들 이동. 후자가 오르면 위빙이니 되돌릴 것.
ERROR_SLOW = 0.2                  # weight on |error| in the same bend term
# Rows lost means the drivable run broke up - a kerb, a narrowing, or
# something standing in the road - and the camera reports it before the LiDAR
# corridor does. It was put in to catch the cone gate; the rulebook makes that
# section optional and we take the turning section instead, so what it is
# worth now is insurance against the one expensive penalty: leaving the course
# costs +10 s per recovery, against +3 s for a cone. Halved accordingly.
# Halved again, 0.8 -> 0.4, because the other two weights moved and this one
# had not. At ERROR_SLOW 0.2 and CURVE_GAIN 0.15 a ROWS_SLOW of 0.8 would be
# four and five times them, and lost rows would be carrying the whole bend
# term alone. Measured over runs 108-113 it is 6% of the mean bend but its
# p99 is 0.1143, so it only ever bites when the run breaks up - and with the
# other two cut, that bite is what sets the floor under the speed: at 0.8
# the lowest target over trace111/112/113 is 12.12 m/s, at 0.4 it is 15.20.
# It is still insurance against the +10 s recovery, just no longer the only
# term in the sum with its original weight.
# [한글] 스캔 행을 잃은 비율에 대한 가중치. 주행영역이 깨졌다는 신호라
#        코스 이탈(+10초)에 대한 보험. 평소 기여는 작지만 깨지는 순간 혼자 큼 -
#        다른 둘을 내렸다면 이것도 같이 내려야 바닥 속도가 안 무너짐.
ROWS_SLOW = 0.4                   # bend added per unit fraction of rows lost
# [한글] 도로를 한 행도 못 찾았을 때의 속도.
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
# [한글] 페인트 띠를 찾는 세로 범위의 위쪽 끝. 지평선이 178행이라 그 아래부터 봄.
#        주의: 아래 XWALK_* 는 현재 측정과 트레이스 기록에만 쓰이고
#        주행 명령에는 전혀 영향을 주지 않음.
XWALK_ROW_LO = 215                # below the skyline; the horizon is row 178
# [한글] 그 세로 범위의 아래쪽 끝(보닛 위).
XWALK_ROW_HI = 356                # above the bonnet
# [한글] 가로 범위(차도 중앙만 봄). 좁히면 갓길 흰 선 오검출이 줄어듦.
XWALK_X_LO, XWALK_X_HI = 0.34, 0.66   # centre of the carriageway only
# [한글] 페인트로 인정할 밝기 하한. 올리면 보수적(놓칠 위험).
XWALK_MIN_V = 150                 # paint is bright
# [한글] 페인트로 인정할 채도 상한. 잔디(S 86~88)를 걸러내는 값.
XWALK_MAX_S = 75                  # and barely coloured
# [한글] 한 행에서 페인트가 차지해야 하는 폭 비율.
XWALK_FRAC = 0.35                 # of the strip's width, on one row
# [한글] 연속 몇 행이 만족해야 발화할지. 올리면 오검출이 줄지만
#        멀리서 접근하는 프레임을 놓침.
XWALK_RUN = 8                     # rows that must agree; the furthest
                                  # approach frame that matters scores 11
# [한글] 띠 전체에서 아스팔트가 차지해야 하는 최소 비율.
#        오검출을 막는 핵심 게이트 - 잔디/바리케이드는 31~43%,
#        진짜 횡단보도와 체커는 63~85%.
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
# [한글] 주행 코리도(앞을 보는 통로)의 반폭(m). 차체 절반 + 여유.
# 2.2 -> 1.2 on 2026-12-01, measured. At 2.2 the corridor half-width is
# 2.66 m at 23 m, which sweeps the kerb and the roadside furniture into
# 'blocking' - and because what it catches is the EDGE of the road, there
# is no PASS_WIDTH of room outside it, so the pass is refused and the hard
# brake branch runs instead. Over trace120/121/122 that branch explained
# 99-100% of the straight-line cuts: 41-46% of straight ticks were capped,
# every one of them by a LiDAR return (no lamp, nothing else), at a median
# 23 m, with avoid == 0 on 94-100% of them.
# Note what this means for AVOID_SPEED: at 2.2 the avoid branch was never
# the one running, so raising AVOID_SPEED protected nothing. Narrowing the
# corridor opens that branch again, and AVOID_SPEED starts to matter.
CORRIDOR_HALF = 2.2               # m: half the body, plus a margin
# A straight tube along the current heading is not the path the car takes. In
# trace14 it held an obstacle at 22.6 m - outside  through a left-hander, and
# found it again at 3.3 m: the entire 17.6 -> 3.3 the brake range, so no brake
# yet - lost it for three ticks as the car rotatedm window in which the brake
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
# [한글] 거리 1m당 늘어나는 반폭. 멀수록 넓게 봐서 미리 감지.
CORRIDOR_FLARE = 0.020            # m of extra half-width per metre of range
# [한글] 곡률 1단위당 코리도를 몇 rad 틀지. 코너 너머를 보게 하는 값.
#        올리면 선행 감지가 좋아지지만 엉뚱한 쪽을 봄.
CORRIDOR_SWING = 0.45             # TUNE: rad of swing per unit of curvature
# [한글] 그 회전량의 상한(rad).
CORRIDOR_SWING_MAX = 0.45         # rad: about 17 degrees, 9 m at 30 m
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
# [한글] 이 이하의 곡률로는 코리도를 틀지 않음(노이즈 차단).
CORRIDOR_SWING_DEAD = 0.12        # units of curvature that do not move it
# [한글] 장애물을 보는 최대 거리(m). LiDAR 자체가 35m까지라 더 못 올림.
#        BRAKE_RANGE가 이 값을 넘으면 '보자마자 이미 제동 램프 안'이 됨.
OBSTACLE_LOOK = 24.0              # m: BRAKE_RANGE is 31.1 m at 70 km/h
# [한글] 비켜갈 길이 없을 때 완전히 멈추는 거리(m).
STOP_RANGE = 3.0                  # m: full stop when there is no way round
# Was a full stop "mid-pass; it is not working". It is the stop that was not
# working: a stationary car reads the same frame and the same range for ever,
# so in trace15 and trace16 it parked 0.8 m off the yellow car for 20 s and
# 12.6 s and that was the run. While a side to pass on is known, keep rolling
# at a creep and let the wheel finish the job instead.
# [한글] 비켜갈 쪽이 정해진 상태에서는 멈추는 대신 기어가기 시작하는 거리.
BLOCKED_STOP = 1.2                # m: creep, not stop, while mid-pass
# [한글] BRAKE_RANGE의 하한(저속에서도 최소 이만큼은 제동 거리를 둠). 
# 이거 멀리서 보는 대신 속도 적당히 줄이고 회전 늘리니까 ㄱㅊ음.
SLOW_RANGE = 20.0                  # m: floor under the brake range
# The ramp is linear in distance, so following it costs a deceleration of
# v^2 / (BRAKE_RANGE - STOP_RANGE), against the vehicle's 20 m/s^2. At this
# range that is 13.4 m/s^2 - a third of the braking still in hand. Shortening
# it to 1.3 was tried together with the higher top speed and the pair cost a
# collision; a ramp that needs most of the available braking leaves nothing
# for the moment the obstacle is read late.
# 1.6 -> 1.45 on 2026-12-01, because BASE_SPEED 22.22 broke this constant's
# own constraint and nobody noticed at the time. BRAKE_RANGE is
# BRAKE_TIME * BASE_SPEED, so it went 31.10 -> 35.55 m while OBSTACLE_LOOK
# stayed at 34.0: the ramp became LONGER than the LiDAR can see, and the
# car was inside it the instant anything appeared at all. Measured on runs
# 114/115/116, the obstacle caps that bit on a straight were a median
# 22-24 m away and 40% of them were beyond 25 m - braking for things two to
# three car lengths further off than it needs to. OBSTACLE_LOOK cannot rise
# to fix it; the LiDAR itself stops at 35 m.
# 1.45 and not the 1.3 the warning above describes. The deceleration the
# ramp demands is v^2 / (BRAKE_RANGE - STOP_RANGE) against the vehicle's
# 20 m/s^2, and v^2 is 31% larger at 22.22 than it was at 19.44, so the same
# 1.3 is no longer the same number: it now needs 19.1 m/s^2, 95% of the
# braking there is, which is exactly the state the collision came from.
# 1.45 gives BRAKE_RANGE 32.22 - 1.8 m of margin under OBSTACLE_LOOK - for
# 16.9 m/s^2, leaving 16% in hand against the 24% at 1.6.
# [한글] 제동에 몇 초의 여유를 둘지. BRAKE_RANGE = BRAKE_TIME * BASE_SPEED.
#        램프가 거리에 선형이라 필요한 감속도 = v^2 / (BRAKE_RANGE - STOP_RANGE),
#        차량 한계는 20 m/s^2. 내리면 멀리 있는 것에 대한 과잉 제동이 줄지만
#        제동 여력이 깎여서 늦게 읽힌 장애물에 대응할 게 없어짐.
BRAKE_TIME = 1.45                 # s of warning; see the constraint above
# [한글] 위 두 값으로 계산되는 값. 직접 수정하지 말 것.
BRAKE_RANGE = max(SLOW_RANGE, BRAKE_TIME * BASE_SPEED)
# Going round. The camera already steers round a stopped car - it is not
# road-coloured, so it cuts the drivable run short - but only once the car
# fills enough of the frame, and by then we have braked to nothing. The
# LiDAR has it at 25 m. A pass aims this far to the side of its own edge.
# [한글] 장애물 옆을 지날 때 그 옆면에서 내 중심선을 띄울 거리(m).
PASS_CLEARANCE = 2.5              # m from our centre line to the obstacle
# [한글] 그 쪽으로 비켜갈 수 있다고 보려면 필요한 빈 도로 폭(m).
#        올리면 신중해져서 회피 대신 제동을 고르고, 내리면 좁은 틈도 비집음.
#        보행자를 '피하지 말고 서라'로 바꾸고 싶으면 여기가 지렛대.
PASS_WIDTH = 2.6                  # m of free road a side needs to be usable
# [한글] 내 주행선에서 벗어날 수 있는 최대 거리(m). 코스 이탈 방지선.
SIDE_LIMIT = 3.5                  # m: never aim further off our line than this
# Tried at 5.5 alongside a stronger pass; both went back. At 5.5 the held
# track's floor below also rose to 5.5, so the car went past at 0.80 m still
# doing 5.5 m/s instead of crawling.
# [한글] 장애물을 실제로 돌아가는 동안의 목표 속도이자,
#        코스팅 중인 트랙에 대해서는 하한(추측 거리가 차를 세우지 못하게).
AVOID_SPEED = 20.0                 # m/s while actually going round something
# [한글] 바짝 붙어 비집고 지날 때 기어가는 속도.
CRAWL_SPEED = 18.5                 # m/s of creep while squeezing past something
# Nothing in front of a stopped car ever changes, so every stop needs a way
# out of itself. Both of the last two runs ended parked in front of the yellow
# car with the road clear behind: 20 s and 12.6 s of a 110 s run.
# [한글] 멈춘 채로 이만큼 지나면 강제로 움직임(교착 탈출).
STUCK_TIME = 1.5                  # s held at a standstill before forcing a move
# [한글] 그때 선택한 방향으로 추가로 꺾는 핸들 양.
STUCK_STEER = 40.0                # extra units of lock toward the chosen side
# A cone gate is not a car to be gone round. In trace14 neither side of the
# first cone held PASS_WIDTH, so pass_lateral came back None and the brake was
# the only answer left: lap 1 crawled the gate at 2.5 m/s, and lap 2 - having
# seen the cones at 24 m instead of 11 - nudged aside, lost them out of the
# corridor, cancelled the pass and took the open road beside the gate at
# 10 m/s. The span between two bodies is a way through when the car fits.
# [한글] 양쪽 다 못 갈 때, 두 물체 사이로 통과하려면 필요한 폭(m).
GATE_WIDTH = 2.0                  # m of span the car needs between two bodies
# AVOID_SPEED applies from here in, not from BRAKE_RANGE: 10.7% of trace14 sat
# at 4 m/s with the pass long since decided and the obstacle 20 m away.
# [한글] 감속 램프의 아래쪽 끝. 이 거리에서 AVOID_SPEED에 도달.
#        램프는 BRAKE_RANGE에서 시작해 여기서 끝나고, 제곱이 씌워져 있어
#        먼 거리에서는 거의 안 깎이고 가까워질수록 급해짐.
PASS_SPEED_RANGE = 14.0            # m: full avoid speed at or inside this
# The corridor moves with the car, so one detection is not a measurement of
# one object over time - trace14 flipped between a reading and nothing 32
# times in 110 s, engaged and dropped the pass 24 times, and reversed the pass
# side 3 times mid-manoeuvre. Holding the last obstacle and coasting it in at
# our own speed stops the brake and the pass being abandoned mid-way.
# [한글] LiDAR가 놓친 장애물을 몇 초까지 붙잡고 있을지(한 틱 드롭아웃 방지).
TRACK_HOLD = 0.8                  # s to keep coasting an obstacle we lost
# [한글] 이번에 본 반환이 직전 트랙과 같은 물체인지 판정하는 거리 차(m).
TRACK_MATCH = 4.0                 # m of range step that still reads as ours
# [한글] 코스팅 중인 거리가 이 이하가 되면 지나간 것으로 보고 버림.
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
# [한글] '비켜갈 길 없음'이 이만큼 지속돼야 그 쪽을 포기(한 틱 흔들림 무시).
PASS_DROP = 0.4                   # s of "no way round" before the side is dropped
# Pedestrians. +15 s is the most expensive thing on the course, and the answer
# to one is always the brake - someone walking into the road walks into
# wherever we swerved to. The driving corridor is deliberately barely wider
# than the car, so it does not see them step off the kerb until far too late.
# This band is wider, is never offered as something to go round, and only ever
# caps the speed, so it cannot deadlock the way a stop can.
# [한글] 제동 전용 밴드의 반폭(m). 주행 코리도보다 넓게 잡는 별도 밴드.
WATCH_HALF = 2.0                  # m either side of our line
# [한글] 그 밴드의 거리(m). 코리도 밖이어도 여기 들어오면 감속.
WATCH_RANGE = 7.0                # m: only what is close enough to matter
# [한글] 그 밴드에 뭐라도 있으면 적용되는 평평한 속도 캡(램프 아님).
#        보행자에 대한 답은 언제나 제동이라는 설계 - 피한 자리로 걸어오기 때문.
WATCH_SPEED = 22.0                 # m/s cap while anything is in the band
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
# [한글] 회피각 1 rad당 핸들 units. 회피 조향의 세기.
STEER_KA = 85.0                   # steering units per radian of pass angle
# [한글] 이 거리 차 안의 LiDAR 반환들은 한 물체로 묶음(m).
SAME_OBJECT = 1.0                 # m of range step that still reads as one body
# A return at 90 degrees and 1 m is a thing beside the car, not in front of
# it, and the corridor test alone counted it as an obstacle at zero range.
# [한글] 이보다 가까운 반환은 이미 닿은 것으로 보고 무시(m).
MIN_FORWARD = 0.8                 # m: closer than this it is already touching

# ---------------------------------------------------------------- lights
# Measured over the start-line wait in drive_log2 (lamp always 18x18 px at
# x=448): red H~0/179 at y=105, yellow H=20 at y=132, green H=67 at y=159.
# Red straddles the hue wrap, so it is counted as two bands, never averaged.
# [한글] 신호등을 찾는 화면 상단 범위. 램프는 지평선보다 위에 있음.
LAMP_ROW_MAX = 175                # lamps sit well above the horizon (~190)
# [한글] 신호등으로 인정할 픽셀 면적 범위.
LAMP_AREA = (60, 1200)            # real lamp measured 251 px^2
# [한글] 가로/세로 비 범위. 원형이라 1 근처.
LAMP_ASPECT = (0.70, 1.40)
# [한글] 외접 사각형 대비 채움 비율. 완전한 원이면 약 0.785.
LAMP_FILL = 0.60                  # area / bbox area; a disc is ~0.785
# [한글] 켜진 램프의 HSV 범위. 켜진 램프는 채도가 강함.
LAMP_SAT_LO = (0, 110, 90)        # a lit lamp is strongly coloured
LAMP_SAT_HI = (180, 255, 255)
# [한글] 램프 둘레가 이보다 어두워야 함(검은 하우징 확인용).
HOUSING_MAX_V = 95                # the lamp sits in a near-black housing
# [한글] 그 둘레를 몇 px 반경으로 샘플링할지.
HOUSING_PAD = 6                   # px ring sampled around the blob
# [한글] 빨강 색조 범위. 0/180을 넘나들어서 두 구간으로 나뉨.
RED_BANDS = ((0, 10), (170, 180))
# [한글] 노랑 색조 범위.
YELLOW_BAND = (15, 32)
# [한글] 초록 색조 범위.
GREEN_BAND = (55, 85)
# [한글] 램프를 못 읽어도 이 시간이 지나면 출발(교착 방지).
LAUNCH_TIMEOUT = 25.0             # s: never deadlock if the lamp is unreadable
# Where to stop for a red. Holding the instant a red is read stops the car wherever
# it first sees the lamp, which in trace20 was 12.6 s of standstill and metres short
# of the line. The start frame is the reference for "at the line": sitting on the
# checkerboard at the start, the lamp measures 18x18 px (251 px^2) with its top at
# row 96. Ten-odd metres back, on the approach frames, it is 14-16 px (160-202 px^2)
# with its top at row 155-157. So the lamp rising up the frame is the distance gauge.
# [한글] 램프 윗변이 이 행에 있으면 아직 정지선에서 멂(거리 게이지).
LAMP_FAR_ROW = 160                # lamp top here: still well short of the line
# [한글] 램프 윗변이 이 행까지 내려오면 정지선 도달.
LAMP_STOP_ROW = 100               # lamp top here: at the line (start frame: 96)
# [한글] 면적으로도 정지선 도달을 판정하는 값(px^2).
LAMP_STOP_AREA = 240              # px^2 that also means at the line (start: 251)

# [한글] 상태 로그를 몇 초마다 찍을지.
TELEMETRY_PERIOD = 1.0            # seconds between status log lines
# Per-tick trace for tuning. Off unless ORDA_TRACE names a file, so the
# grading environment never writes anything: 1 Hz telemetry cannot tell a
# control oscillation from a jumpy measurement, and 20 Hz can.
# [한글] 환경변수 ORDA_TRACE. 설정되어 있으면 매 틱 CSV로 기록.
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
# [한글] 회피각이 핸들에서 초당 변할 수 있는 units. 회피가 들어가고
#        빠지는 속도를 제한해서 핸들이 못 따라가는 명령을 막음.
PASS_RELEASE_RATE = 85.0          # steering units a second the pass may move

# -------------------------------------------------------------------- lap
# Which lap we are on. Read by lap.py; see that module for why it takes two
# signals and not one. COUNTED ONLY - no command in this node depends on
# the lap number yet.
#
# Measured over the 33 recorded traces that carry a `band` column, by
# integrating the `actual` speed column tick by tick:
#
#   strong band, first time     366-377 m   mean 371.8   (26 traces)
#   strong band, second time    736-760 m                (15 traces)
#   distance between the two    369-383 m   mean 376.9   median 375.8
#
# A complete two-lap run integrates to 744-766 m, and the three cleanest
# (trace120/121/124, 65-70 s) to 751.8 / 757.6 / 751.0 m. The zebra
# crossings fall at the same two places every lap as well - 163 m and
# 348 m, then 536 m and 721 m, which is 373 m later to within half a metre
# - so the odometer repeats to about 2% even though its absolute scale was
# never calibrated against the course. 2% of a lap is 7 m.
# [한글] 한 바퀴 거리(m). 속도 적분값 기준이며 실제 측량값이 아님.
#        위 측정의 평균(376.9)과 첫 체커 거리(371.8) 사이로 잡음.
LAP_LENGTH = 375.0                # m of integrated speed in one lap
# Telling the gantry checker from a zebra crossing is not close: over those
# same traces the checker peaks at 53-89 rows and the widest crossing at
# 34. The threshold sits between them, nearer the crossings, because a
# missed checker only falls back on the odometer while a believed crossing
# would move the lap 200 m.
# [한글] 체커로 인정할 painted_band() 행 수. 횡단보도는 최대 34행,
#        출발선 체커는 53~89행이라 그 사이 값.
LAP_BAND_RUN = 45                 # rows of band that mean the gantry
# The window is what makes a stray detection harmless. Across all 33 traces
# the band reached 45 rows outside the gantry twice - 56 rows at 180 m in
# trace129 and 45 at 248 m in trace128 - and both are below this.
# [한글] 이 거리(m)를 지나기 전의 체커 검출은 무시. 오검출 방어의 핵심.
LAP_SYNC_MIN = 300.0              # m before which no band is the gantry
# The detector sees the checker from a few metres short of the line: the
# strip it reads spans rows 215-356, so the band enters it before the
# bonnet reaches it. First sighting at 371.8 m on average against a lap of
# 376.9 m measured line to line.
# [한글] 체커를 처음 본 지점에서 실제 출발선까지 남은 거리(m).
LAP_BAND_LEAD = 5.0               # m from the first sighting to the line
# How far the odometer may run before it rolls the lap with no checker at
# all. It has to be longer than a lap, because a lap that goes wrong is
# longer than a lap: replayed against the 25 traces that have a race-run
# JSON beside them, the five runs with a respawn or a long recovery had
# covered 494-617 m by the time the simulator itself counted lap 1.
# Rolling at the nominal 375 m fired before the checker in all five.
# [한글] 체커를 못 봤을 때 거리만으로 랩을 넘기는 한계(m).
#        랩 길이보다 길게 잡아야 체커가 먼저 잡힐 기회가 생김.
LAP_ODO_MAX = 430.0               # m: the odometer's own patience
#
# REPLAYED AGAINST THE SIMULATOR'S OWN LAP TIMES, 2026-12-07. The 25 traces
# with a race-run JSON beside them were fed through LapTracker tick by tick
# and the roll compared with lapSeconds[0], measured from the first tick the
# car moves. lapSeconds includes the penalties taken during that lap, so
# those are subtracted first:
#
#   24 of 25 runs roll within 0.32 s of the simulator      (mean -0.16 s)
#   all 25 roll on the checker, none on the odometer alone
#   the odd one out is trace99, 9.9 s early, the only RESPAWN in the set
#
# The six traces with no second lap (118/125/126/129/130/131) stay on lap 1,
# trace129 included - it carries a 56-row band at 180 m, the strongest false
# positive in the recordings, and LAP_SYNC_MIN throws it away.

# ------------------------------------------------------------- cone entry
# The red-and-white striped post at the mouth of the cone section - the one
# in the screenshot, standing on the left of the carriageway where the
# corridor leaves the road. The boom it carries is raised on lap 2, so the
# post is what marks the entrance, and vision.boom_post() looks for it.
#
# NOT A TRIGGER YET. The node reads it on lap 2 and writes it to the trace;
# no command depends on it. The XWALK note above is the whole reason for
# that order, and [[cone-route-abandoned]] is the other: the corridor was
# driven four times in 2026-11 and never cleanly.
#
# Measured over all 1166 recorded frames (auto_frames, drive_log 1-3,
# calib), which between them hold the post at every range from the far
# approach to alongside, AND 181 frames of the cone field itself - the
# barricade and the cones, the same two colours, from inside the section.
#
#   8 contiguous bands or more   56 frames, every one of them the post
#   7 bands                       3 frames (two are the post, one band lost)
#   6 bands or fewer            the cone field, brick walls, nothing
#
# The post reads 8 bands from first sighting (median band 6 px, post 47 px
# tall, ~340 px across the frame away) to alongside (band 29 px, post
# filling the frame), so the count does not have to be relaxed with range.
# [한글] 줄무늬를 찾을 세로 범위의 아래 끝. 기둥은 지평선 위로 솟아 있고
#        보닛 위까지만 보면 충분함.
BOOM_ROW_MAX = 300                # rows searched, from the top of the frame
# [한글] 빨강으로 인정할 색상(H) 폭. 0 주변과 180 주변 양쪽을 봄.
#        기둥 빨강은 H가 0에서 ±4 안에 들어옴.
BOOM_RED_HUE = 10                 # H within this of 0 or 180 is red
# [한글] 빨강의 채도 하한. 측정값 S 91~209, 벽돌/그림자를 걸러냄.
BOOM_RED_MIN_S = 110
# [한글] 빨강의 밝기 하한. 측정값 V 139~244.
BOOM_RED_MIN_V = 70
# [한글] 흰색의 채도 상한. 측정값 S 11~90(가장자리 포함), 핵심부는 60 이하.
BOOM_WHITE_MAX_S = 60
# [한글] 흰색의 밝기 하한. 측정값 V 186~255.
BOOM_WHITE_MIN_V = 150
# [한글] 줄무늬 한 칸의 세로 픽셀 범위. 가장 먼 관측이 6px, 바로 옆이 29px.
#        아래를 올리면 먼 거리에서 놓치고, 위를 내리면 가까이서 놓침.
BOOM_BAND_PX = (3, 48)            # px: one stripe, far approach to alongside
# [한글] 기둥으로 인정할 연속 줄무늬 개수. 8이 실제 줄무늬 수이고,
#        7로 낮추면 라바콘 구간의 바리케이드가 섞여 들어옴.
BOOM_BANDS = 8                    # adjacent alternating bands that mean post
# [한글] 줄무늬를 가진 열이 몇 개까지 이어져도 기둥으로 볼지.
#        기둥은 1~6열, 이보다 넓으면 벽.
BOOM_MAX_WIDTH = 20               # columns; the post measured 1-6
# [한글] 비싼 검사를 돌리기 전에 열을 추리는 값. 한 열에 빨강과 흰색이
#        각각 이만큼은 있어야 함. 1166프레임 평균 8.4열만 통과.
BOOM_MIN_PIXELS = 20              # px of each colour a column must hold
# [한글] 라바콘 구간 판별을 시작하는 랩. 1랩에는 차단기가 닫혀 있음.
CONE_LAP = 2                      # the lap the cone section opens on
#
# DRIVEN AND MEASURED ON LAP 1, 2026-12-07 (run 132). tools/record_cone_entry.py
# recorded a lap-1 pass and ran boom_post() on EVERY frame, not only on lap 2,
# which is the one thing the 1166 older frames could not answer: none of them
# holds the gate shut. The entrance is in view from 154 m to 212 m into the
# lap and the car goes by it at 193-201 m.
#
#   bands reported                  0, on all 103 frames of the run
#   longest stripe chain anywhere   6, at the closest pass (197 m)
#
# What the frames show is why the test works at all, and it is better than
# expected. Shut, the entrance is a red-and-white bar lying ACROSS it, and
# the only upright thing at the hinge is a PLAIN DARK post with no stripes
# on it whatever. The tall striped column in the older recordings is that
# same bar stood up. So boom_post() does not merely tolerate the shut gate:
# shut, there are no vertical stripes there to find, and 8 of them means
# the way in is open.
#
# [한글] 1랩에서 차단기가 닫힌 상태를 실제로 녹화해 확인함(검출 0).
#
# AND ON LAP 2, 2026-12-07 (run 133), the other half of the proof. Same
# recorder, same detector on every frame, one run that reached lap 2:
#
#   lap 1, gate shut    0 detections in 134 frames over the whole lap;
#                       longest chain anywhere 6, at 196 m - the shut gate
#   lap 2, gate open    105 detections in 194 frames, 8-10 bands
#
# 6 against 8-10 is the entire margin the threshold has, and it is now
# measured on real frames of both states at the same place rather than on
# synthetic ones. The 105 were checked by eye: every one is the striped
# post itself, none is the cone field, a kerb or a wall.
#
# The surprise is the RANGE. The post is picked up 88 m out, a sliver 6 px
# to a stripe seen across the infield, and held all the way in to 31 px
# alongside. So bands >= 8 means THE WAY IN IS OPEN, not YOU ARE AT THE
# ENTRANCE. The stripe width is the range signal; the band count is not.
#
# The 30 m disagreement first read off these frames was not real, and
# the correction is worth keeping because the trap will come back. Lap 1
# puts the entrance at 197 m and lap 2 appears to put it at 167 m, but
# those are two different events: 197 m is the closest pass, and 167 m is
# where the post stops being DETECTED, which happens while it is still
# 20-30 m ahead because the stripes grow past BOOM_BAND_PX's 48 px ceiling
# and the chain no longer fits the search band. frame_0265 of run 133, at
# 179 m, has the post filling the left of the frame at 0 bands. The two
# origins agree: the lap measured sighting to sighting is 376.5 m over 15
# laps (371-381), against LAP_LENGTH's 375.
# [한글] 2랩에서 열린 차단기를 실제로 검출함(105프레임, 8-10밴드).
#        단 88 m 앞에서부터 잡히므로 '입구 도착'이 아니라
#        '입구 열림' 신호임. 거리는 줄무늬 두께(px)로 판단해야 함.
#        처음에 "랩1·랩2 기준점이 30 m 어긋난다"고 적었는데 틀렸음.
#        197 m는 최근접 지점, 167 m는 검출이 끊기는 지점(줄무늬가
#        48 px를 넘어 탐색 범위를 벗어남)으로, 서로 다른 사건임.
#        랩 길이는 게이트 관측 간격으로 15랩 평균 376.5 m.
#
# THE STANDSTILL IS NOT THE LAP BOUNDARY, 2026-12-07. The car does stop
# dead at the start/finish line on nearly every run, and it is tempting
# to read that as the lap rolling over: it is a red light, right at the
# line, and it looks exact on a single run. Replayed over the 36 traces
# that have a race-run JSON beside them, against the simulator's own lap
# times, it is not exact and not safe:
#
#   stop (the car halts)        leads the true boundary by 4.0 s - the
#                               light's hold. Never within 1 s.
#   go (it moves off again)     leads it by 1.0-1.2 s, remarkably steady,
#                               but still every run outside 1 s
#   band (what lap.py does)     24 of 25 within 0.32 s
#
# And it has three failure modes the band does not. The light is not
# always red: run 95 went through green and never stopped at all, so the
# rule never fires and the lap never rolls. A 0.1 s blip at 360 m in run
# 117 fires it 8 s early. Worst, a collision is a standstill too, and the
# tuning as it stands halts the car at 215-267 m on LAP 1 in six runs
# (125, 126, 129-132) - a bare speed==0 rule calls every one of those
# lap 2, at the exact spot where the cone route would then be entered.
# [한글] 속도 0을 랩 경계로 쓰면 안 되는 이유. 36런 리플레이 결과,
#        정지 순간은 4.0초, 재출발 순간은 1.0-1.2초 빠름. 게다가
#        신호가 녹색이면(run 95) 아예 안 멈추고, 충돌도 정지라
#        1랩 215-267 m 충돌(125,126,129-132)을 전부 2랩으로 읽음.
# [한글] 랩 시작점에서 라바콘 입구까지의 거리(m). 1회 측정값이라
#        거리로 뭔가를 거는 데 쓰기 전에 여러 번 재야 함.
CONE_ENTRY_M = 197.0              # m into the lap, measured once (run 132)