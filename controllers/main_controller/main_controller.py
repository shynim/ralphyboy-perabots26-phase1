"""
main_controller.py - PeraBots 2026 University Category
Complete Phase 1 Controller:
  - Section 1: IMU + Wheel Encoder Odometry & Online Occupancy Grid A*
  - Section 2: Continuous-Motion Micromouse Graph Explorer, RGB Dead-End Counter & LED Finisher
"""

from controller import Robot
import math
import heapq
from collections import deque

TIME_STEP = 16
MAX_SPEED = 6.28  # rad/s

# Robot physical constants (TwoWheelRobot.proto)
WHEEL_RADIUS = 0.02
AXLE_LENGTH = 0.064
AXLE_OFFSET_X = 0.012  # Wheel axle is at X = +0.012m in robot local frame

# Initial robot origin pose from Arena.wbt
START_ORIGIN_X = 2.26866
START_ORIGIN_Y = 0.159772
START_YAW = 2.323564

# Section 1 Occupancy Grid (2cm resolution covering Section 1 + Transition Zone)
GRID_RES = 0.02
GRID_W = int(round(2.44 / GRID_RES)) + 1  # 123 columns
GRID_H = int(round(1.50 / GRID_RES)) + 1  # 76 rows (up to Y=1.50m into Maze Cell r1,c1)

FREE = 0
HARD_OBS = 2
RAW_HIT = 3

# Section 2 Maze Constants (9 columns x 4 rows, 25cm pitch)
MAZE_ROWS = 4
MAZE_COLS = 9
CELL_SIZE = 0.25
MAZE_ORIGIN_X = 0.220   # Center X of Column 0 (c=1 in 1-based)
MAZE_ORIGIN_Y = 1.455   # Center Y of Row 0    (r=1 in 1-based)

# Cardinal Directions: 0=North (+Y), 1=East (+X), 2=South (-Y), 3=West (-X)
DIR_NAMES = ['N', 'E', 'S', 'W']
DIR_YAW = [math.pi / 2.0, 0.0, -math.pi / 2.0, math.pi]
DIR_DR = [1, 0, -1, 0]
DIR_DC = [0, 1, 0, -1]


def wrap_angle(angle):
    """Wrap angle to (-pi, pi]."""
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle <= -math.pi:
        angle += 2.0 * math.pi
    return angle


class PeraBotsController:
    def __init__(self):
        self.robot = Robot()

        # 1. Motors
        self.left_motor = self.robot.getDevice('left_wheel_motor')
        self.right_motor = self.robot.getDevice('right_wheel_motor')
        self.left_motor.setPosition(float('inf'))
        self.right_motor.setPosition(float('inf'))
        self.left_motor.setVelocity(0.0)
        self.right_motor.setVelocity(0.0)

        # 2. Wheel Encoders
        self.left_enc = self.robot.getDevice('left_wheel_sensor')
        self.right_enc = self.robot.getDevice('right_wheel_sensor')
        self.left_enc.enable(TIME_STEP)
        self.right_enc.enable(TIME_STEP)

        # 3. IMU & Gyro
        self.imu = self.robot.getDevice('imu')
        self.imu.enable(TIME_STEP)
        self.gyro = self.robot.getDevice('gyro')
        self.gyro.enable(TIME_STEP)

        # 4. Ground Camera
        self.cam = self.robot.getDevice('ground_cam')
        self.cam.enable(TIME_STEP)

        # 5. Status LEDs (Strictly OFF until parked in End Cell)
        self.led_blue = self.robot.getDevice('led_blue')
        self.led_green = self.robot.getDevice('led_green')
        self.led_blue.set(0)
        self.led_green.set(0)

        # 6. 11-Beam Distance Sensor Array
        self.sensor_specs = [
            ('ds_front', 0.040,  0.000,  0.0),
            ('ds_fl12',  0.039,  0.008,  0.209440),
            ('ds_fr12',  0.039, -0.008, -0.209440),
            ('ds_fl25',  0.038,  0.015,  0.436332),
            ('ds_fr25',  0.038, -0.015, -0.436332),
            ('ds_fl40',  0.034,  0.020,  0.698132),
            ('ds_fr40',  0.034, -0.020, -0.698132),
            ('ds_fl60',  0.028,  0.024,  1.047198),
            ('ds_fr60',  0.028, -0.024, -1.047198),
            ('ds_left',  0.012,  0.025,  1.570796),
            ('ds_right', 0.012, -0.025, -1.570796),
        ]
        self.ds = {}
        for name, _, _, _ in self.sensor_specs:
            dev = self.robot.getDevice(name)
            dev.enable(TIME_STEP)
            self.ds[name] = dev

        # Odometry State (tracks wheel axle midpoint in global meters)
        self.yaw = START_YAW
        self.x = START_ORIGIN_X + AXLE_OFFSET_X * math.cos(START_YAW)
        self.y = START_ORIGIN_Y + AXLE_OFFSET_X * math.sin(START_YAW)
        self.prev_left_enc = None
        self.prev_right_enc = None

        # Section 1 Occupancy Grid
        self.grid = [[FREE for _ in range(GRID_H)] for _ in range(GRID_W)]
        self.soft_cost = [[0.0 for _ in range(GRID_H)] for _ in range(GRID_W)]
        self._init_static_arena_walls()

        # High-Level State Machine
        self.state = "SECTION1_TO_GATE"
        self.gate_approach_goal = (0.22, 1.10)
        self.maze_entry_goal = (0.22, 1.455)  # Center of Maze Cell (r=0, c=0)
        self.path = []
        self.step_count = 0

        # Section 2 Maze Data Structures (0-indexed: r in 0..3, c in 0..8)
        self.visited = [[False for _ in range(MAZE_COLS)] for _ in range(MAZE_ROWS)]
        # walls[r][c][d] = True if wall blocks direction d (0=N, 1=E, 2=S, 3=W)
        self.walls = [[[False for _ in range(4)] for _ in range(MAZE_COLS)] for _ in range(MAZE_ROWS)]
        self._init_maze_outer_borders()

        self.cell_color = [[None for _ in range(MAZE_COLS)] for _ in range(MAZE_ROWS)]
        self.blue_count = 0
        self.green_count = 0
        self.end_cell = (3, 8)  # Default top-right (r=3, c=8), dynamically updated when Red tile seen

        # Continuous Micromouse Motion State
        self.curr_r = 0
        self.curr_c = 0
        self.curr_dir = 0  # 0=North (+Y)
        self.maze_substate = "TURN"
        self.planned_cell_queue = deque()
        self.stop_timer = 0

    # ==================================================================
    # Localization & Sensor Fusion
    # ==================================================================
    def update_odometry(self):
        _, _, self.yaw = self.imu.getRollPitchYaw()
        l_val = self.left_enc.getValue()
        r_val = self.right_enc.getValue()

        if self.prev_left_enc is None:
            self.prev_left_enc = l_val
            self.prev_right_enc = r_val
            return

        dl = (l_val - self.prev_left_enc) * WHEEL_RADIUS
        dr = (r_val - self.prev_right_enc) * WHEEL_RADIUS
        self.prev_left_enc = l_val
        self.prev_right_enc = r_val

        ds = 0.5 * (dl + dr)
        self.x += ds * math.cos(self.yaw)
        self.y += ds * math.sin(self.yaw)

    def get_floor_rgb(self):
        """Read average RGB over central 4x4 pixels of the 8x8 ground camera."""
        img = self.cam.getImage()
        r_sum, g_sum, b_sum = 0, 0, 0
        for px in range(2, 6):
            for py in range(2, 6):
                r_sum += self.cam.imageGetRed(img, 8, px, py)
                g_sum += self.cam.imageGetGreen(img, 8, px, py)
                b_sum += self.cam.imageGetBlue(img, 8, px, py)
        return r_sum // 16, g_sum // 16, b_sum // 16

    def classify_floor_tile(self):
        """Classify floor under ground_cam into 'BLUE', 'GREEN', 'RED', 'BLACK', or 'WHITE'."""
        r, g, b = self.get_floor_rgb()
        if r > 60 and g < 25 and b < 25:
            return 'RED'
        if g > 35 and g > r * 2 and g > b * 2:
            return 'GREEN'
        if b > 30 and b > r * 2 and b > g * 2:
            return 'BLUE'
        if r < 30 and g < 30 and b < 30:
            return 'BLACK'
        return 'WHITE'

    # ==================================================================
    # Section 1: Occupancy Grid + 8-Connected A*
    # ==================================================================
    def world_to_grid(self, wx, wy):
        gx = max(0, min(GRID_W - 1, int(round(wx / GRID_RES))))
        gy = max(0, min(GRID_H - 1, int(round(wy / GRID_RES))))
        return gx, gy

    def grid_to_world(self, gx, gy):
        return gx * GRID_RES, gy * GRID_RES

    def _mark_obstacle_cell(self, cx, cy, hard_radius_cells=3, soft_radius_cells=5):
        if not (0 <= cx < GRID_W and 0 <= cy < GRID_H):
            return
        if self.grid[cx][cy] == RAW_HIT:
            return
        self.grid[cx][cy] = RAW_HIT

        for dx in range(-soft_radius_cells, soft_radius_cells + 1):
            for dy in range(-soft_radius_cells, soft_radius_cells + 1):
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < GRID_W and 0 <= ny < GRID_H:
                    dist_sq = dx * dx + dy * dy
                    if dist_sq <= hard_radius_cells * hard_radius_cells:
                        if self.grid[nx][ny] != RAW_HIT:
                            self.grid[nx][ny] = HARD_OBS
                    elif dist_sq <= soft_radius_cells * soft_radius_cells:
                        penalty = 5.0 * (1.0 - math.sqrt(dist_sq) / (soft_radius_cells + 1))
                        if penalty > self.soft_cost[nx][ny]:
                            self.soft_cost[nx][ny] = penalty

    def _init_static_arena_walls(self):
        for gx in range(GRID_W):
            self._mark_obstacle_cell(gx, 0, hard_radius_cells=2, soft_radius_cells=3)
        for gy in range(int(round(1.22 / GRID_RES)) + 1):
            self._mark_obstacle_cell(0, gy, hard_radius_cells=2, soft_radius_cells=3)
            self._mark_obstacle_cell(GRID_W - 1, gy, hard_radius_cells=2, soft_radius_cells=3)

        gy_top = int(round(1.22 / GRID_RES))
        for gx in range(GRID_W):
            wx = gx * GRID_RES
            if wx <= 0.10 or wx >= 0.34:
                self._mark_obstacle_cell(gx, gy_top, hard_radius_cells=2, soft_radius_cells=3)

        gx_left_cham = int(round(0.095 / GRID_RES))
        gx_right_cham = int(round(0.345 / GRID_RES))
        for gy in range(gy_top, GRID_H):
            self._mark_obstacle_cell(gx_left_cham, gy, hard_radius_cells=2, soft_radius_cells=2)
            self._mark_obstacle_cell(gx_right_cham, gy, hard_radius_cells=2, soft_radius_cells=2)

    def update_map_from_sensors(self):
        cos_y = math.cos(self.yaw)
        sin_y = math.sin(self.yaw)

        for name, px, py, mount_ang in self.sensor_specs:
            dist = self.ds[name].getValue() / 1000.0
            if dist < 1.42:
                rx = px - AXLE_OFFSET_X
                ry = py
                sx = self.x + rx * cos_y - ry * sin_y
                sy = self.y + rx * sin_y + ry * cos_y

                ray_ang = self.yaw + mount_ang
                hx = sx + dist * math.cos(ray_ang)
                hy = sy + dist * math.sin(ray_ang)

                if 0.02 <= hx <= 2.42 and 0.02 <= hy <= 1.20:
                    gx, gy = self.world_to_grid(hx, hy)
                    self._mark_obstacle_cell(gx, gy, hard_radius_cells=3, soft_radius_cells=5)

    def plan_astar(self, goal_wx, goal_wy):
        start_gx, start_gy = self.world_to_grid(self.x, self.y)
        goal_gx, goal_gy = self.world_to_grid(goal_wx, goal_wy)

        open_heap = [(0.0, start_gx, start_gy)]
        came_from = {}
        g_score = {(start_gx, start_gy): 0.0}

        neighbors = [
            (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (-1, -1, 1.4142)
        ]

        while open_heap:
            _, cx, cy = heapq.heappop(open_heap)
            if (cx, cy) == (goal_gx, goal_gy):
                path = []
                curr = (cx, cy)
                while curr in came_from:
                    path.append(self.grid_to_world(curr[0], curr[1]))
                    curr = came_from[curr]
                path.reverse()
                return path

            for dx, dy, move_cost in neighbors:
                nx, ny = cx + dx, cy + dy
                if not (0 <= nx < GRID_W and 0 <= ny < GRID_H):
                    continue
                dist_from_start_sq = (nx - start_gx) ** 2 + (ny - start_gy) ** 2
                if self.grid[nx][ny] >= HARD_OBS and dist_from_start_sq > 4:
                    continue

                cell_penalty = self.soft_cost[nx][ny]
                if self.grid[nx][ny] >= HARD_OBS:
                    cell_penalty += 30.0

                tentative_g = g_score[(cx, cy)] + move_cost + cell_penalty
                if tentative_g < g_score.get((nx, ny), float('inf')):
                    came_from[(nx, ny)] = (cx, cy)
                    g_score[(nx, ny)] = tentative_g
                    h = math.hypot(goal_gx - nx, goal_gy - ny)
                    heapq.heappush(open_heap, (tentative_g + h, nx, ny))

        return [(goal_wx, goal_wy)]

    def compute_section1_speeds(self):
        target_wx, target_wy = (
            self.gate_approach_goal if self.state == "SECTION1_TO_GATE" else self.maze_entry_goal
        )
        for wx, wy in self.path:
            if math.hypot(wx - self.x, wy - self.y) >= 0.16:
                target_wx, target_wy = wx, wy
                break
        else:
            if self.path:
                target_wx, target_wy = self.path[-1]

        desired_yaw = math.atan2(target_wy - self.y, target_wx - self.x)
        heading_err = wrap_angle(desired_yaw - self.yaw)
        omega_z = self.gyro.getValues()[2]

        d_front = self.ds['ds_front'].getValue() / 1000.0
        d_fl12 = self.ds['ds_fl12'].getValue() / 1000.0
        d_fr12 = self.ds['ds_fr12'].getValue() / 1000.0
        d_fl25 = self.ds['ds_fl25'].getValue() / 1000.0
        d_fr25 = self.ds['ds_fr25'].getValue() / 1000.0
        d_fl40 = self.ds['ds_fl40'].getValue() / 1000.0
        d_fr40 = self.ds['ds_fr40'].getValue() / 1000.0

        min_front = min(d_front, d_fl12, d_fr12)
        repulse_turn = 0.0
        if d_fl25 < 0.14 or d_fl40 < 0.12:
            repulse_turn -= 1.8 * (0.15 - min(d_fl25, d_fl40)) / 0.15
        if d_fr25 < 0.14 or d_fr40 < 0.12:
            repulse_turn += 1.8 * (0.15 - min(d_fr25, d_fr40)) / 0.15

        if abs(heading_err) > 0.78 or min_front < 0.09:
            v_fwd = 0.0
            turn_cmd = 3.5 * heading_err - 0.15 * omega_z
            if min_front < 0.09 and abs(heading_err) < 0.3:
                turn_cmd = 2.5 if (d_fl25 + d_fl40) > (d_fr25 + d_fr40) else -2.5
        else:
            speed_scale = max(0.25, math.cos(heading_err))
            if min_front < 0.22:
                speed_scale *= max(0.3, (min_front - 0.08) / 0.14)
            v_fwd = 0.85 * MAX_SPEED * speed_scale
            turn_cmd = 3.2 * heading_err + repulse_turn - 0.15 * omega_z

        left_spd = max(-MAX_SPEED, min(MAX_SPEED, v_fwd - turn_cmd))
        right_spd = max(-MAX_SPEED, min(MAX_SPEED, v_fwd + turn_cmd))
        return left_spd, right_spd

    # ==================================================================
    # Section 2: Continuous-Motion Micromouse Graph Explorer
    # ==================================================================
    def _init_maze_outer_borders(self):
        """Set known outer boundary walls of the 9x4 maze."""
        for r in range(MAZE_ROWS):
            for c in range(MAZE_COLS):
                if r == MAZE_ROWS - 1:
                    self.walls[r][c][0] = True  # North border
                if c == MAZE_COLS - 1:
                    self.walls[r][c][1] = True  # East border
                if r == 0:
                    self.walls[r][c][2] = True  # South border (including entrance behind us!)
                if c == 0:
                    self.walls[r][c][3] = True  # West border

    def cell_to_world(self, r, c):
        return MAZE_ORIGIN_X + c * CELL_SIZE, MAZE_ORIGIN_Y + r * CELL_SIZE

    def _set_wall(self, r, c, d, is_wall=True):
        """Record wall at cell (r, c) in direction d and mirror it on the neighbor cell."""
        if not (0 <= r < MAZE_ROWS and 0 <= c < MAZE_COLS):
            return
        self.walls[r][c][d] = is_wall
        nr, nc = r + DIR_DR[d], c + DIR_DC[d]
        if 0 <= nr < MAZE_ROWS and 0 <= nc < MAZE_COLS:
            opp_d = (d + 2) % 4
            self.walls[nr][nc][opp_d] = is_wall

    def scan_current_cell(self, r, c):
        """
        Scan walls and floor color of cell (r, c) on the fly without stopping!
        Also snaps any small odometry drift against physical maze walls.
        """
        cx, cy = self.cell_to_world(r, c)
        d_front = self.ds['ds_front'].getValue() / 1000.0
        d_left = self.ds['ds_left'].getValue() / 1000.0
        d_right = self.ds['ds_right'].getValue() / 1000.0

        dir_f = self.curr_dir
        dir_l = (self.curr_dir + 3) % 4
        dir_r = (self.curr_dir + 1) % 4

        # 1. Detect walls within current cell (< 0.175m from sensor)
        wall_f = d_front < 0.175
        wall_l = d_left < 0.175
        wall_r = d_right < 0.175

        self._set_wall(r, c, dir_f, wall_f)
        self._set_wall(r, c, dir_l, wall_l)
        self._set_wall(r, c, dir_r, wall_r)

        # 2. Drift-Free Odometry Wall Calibration
        # Distance from wheel axle to front sensor is +0.028m; to side sensors is 0.025m.
        # Distance from cell center to inner wall face is 0.25/2 - 0.006 = 0.119m.
        if abs(wrap_angle(self.yaw - DIR_YAW[self.curr_dir])) < 0.15:
            if wall_f and d_front < 0.15:
                # Expected distance from cell center to axle along heading = 0.119 - (d_front + 0.028)
                offset_along = 0.119 - (d_front + 0.028)
                if self.curr_dir == 0:    # North (+Y)
                    self.y = 0.6 * self.y + 0.4 * (cy + offset_along)
                elif self.curr_dir == 2:  # South (-Y)
                    self.y = 0.6 * self.y + 0.4 * (cy - offset_along)
                elif self.curr_dir == 1:  # East (+X)
                    self.x = 0.6 * self.x + 0.4 * (cx + offset_along)
                elif self.curr_dir == 3:  # West (-X)
                    self.x = 0.6 * self.x + 0.4 * (cx - offset_along)

            if wall_l and d_left < 0.15:
                offset_lat = 0.119 - (d_left + 0.025)
                if self.curr_dir == 0:    # Left is West (-X)
                    self.x = 0.6 * self.x + 0.4 * (cx - offset_lat)
                elif self.curr_dir == 2:  # Left is East (+X)
                    self.x = 0.6 * self.x + 0.4 * (cx + offset_lat)
                elif self.curr_dir == 1:  # Left is North (+Y)
                    self.y = 0.6 * self.y + 0.4 * (cy + offset_lat)
                elif self.curr_dir == 3:  # Left is South (-Y)
                    self.y = 0.6 * self.y + 0.4 * (cy - offset_lat)
            elif wall_r and d_right < 0.15:
                offset_lat = 0.119 - (d_right + 0.025)
                if self.curr_dir == 0:    # Right is East (+X)
                    self.x = 0.6 * self.x + 0.4 * (cx + offset_lat)
                elif self.curr_dir == 2:  # Right is West (-X)
                    self.x = 0.6 * self.x + 0.4 * (cx - offset_lat)
                elif self.curr_dir == 1:  # Right is South (-Y)
                    self.y = 0.6 * self.y + 0.4 * (cy - offset_lat)
                elif self.curr_dir == 3:  # Right is North (+Y)
                    self.y = 0.6 * self.y + 0.4 * (cy + offset_lat)

        # 3. Classify Floor Color (Count each colored cell at most ONCE)
        tile = self.classify_floor_tile()
        if self.cell_color[r][c] is None:
            if tile == 'BLUE':
                self.cell_color[r][c] = 'BLUE'
                self.blue_count += 1
                print(f"*** [TILE DETECTED] Cell (r={r+1}, c={c+1}) is BLUE! "
                      f"(Totals -> Blue: {self.blue_count}, Green: {self.green_count}) ***")
            elif tile == 'GREEN':
                self.cell_color[r][c] = 'GREEN'
                self.green_count += 1
                print(f"*** [TILE DETECTED] Cell (r={r+1}, c={c+1}) is GREEN! "
                      f"(Totals -> Blue: {self.blue_count}, Green: {self.green_count}) ***")
            elif tile == 'RED' and (r > 0 or c > 0):
                self.cell_color[r][c] = 'RED'
                self.end_cell = (r, c)
                print(f"*** [END CELL LOCATED] Red End Marker at Cell (r={r+1}, c={c+1}) ***")
            else:
                self.cell_color[r][c] = 'BLACK'

        self.visited[r][c] = True

    def find_path_to_next_target(self):
        """
        BFS over known maze walls:
        1. Find shortest path to the nearest UNVISITED cell (excluding end_cell unless it's the only one left).
           Prefers continuing straight if an unvisited neighbor is right in front!
        2. If ALL reachable cells have been visited, return shortest path to self.end_cell.
        """
        start = (self.curr_r, self.curr_c)

        # Ordering of directions to check: prefer current heading first (for continuous straight motion!),
        # then Left, Right, Back.
        pref_dirs = [
            self.curr_dir,
            (self.curr_dir + 3) % 4,
            (self.curr_dir + 1) % 4,
            (self.curr_dir + 2) % 4
        ]

        # BFS 1: Search for nearest unvisited non-end cell
        queue = deque([start])
        came_from = {start: None}
        found_target = None
        fallback_end_target = None

        while queue:
            cr, cc = queue.popleft()
            if not self.visited[cr][cc]:
                if (cr, cc) != self.end_cell:
                    found_target = (cr, cc)
                    break
                elif fallback_end_target is None:
                    fallback_end_target = (cr, cc)

            for d in pref_dirs:
                if not self.walls[cr][cc][d]:
                    nr, nc = cr + DIR_DR[d], cc + DIR_DC[d]
                    if 0 <= nr < MAZE_ROWS and 0 <= nc < MAZE_COLS and (nr, nc) not in came_from:
                        came_from[(nr, nc)] = (cr, cc, d)
                        queue.append((nr, nc))

        target = found_target
        going_to_finish = False

        if target is None:
            # All non-end reachable cells are visited! Now head to End Cell!
            target = self.end_cell
            going_to_finish = True
            if target not in came_from:
                # Re-run BFS specifically to self.end_cell
                queue = deque([start])
                came_from = {start: None}
                while queue:
                    cr, cc = queue.popleft()
                    if (cr, cc) == target:
                        break
                    for d in pref_dirs:
                        if not self.walls[cr][cc][d]:
                            nr, nc = cr + DIR_DR[d], cc + DIR_DC[d]
                            if 0 <= nr < MAZE_ROWS and 0 <= nc < MAZE_COLS and (nr, nc) not in came_from:
                                came_from[(nr, nc)] = (cr, cc, d)
                                queue.append((nr, nc))

        if target == start and going_to_finish:
            return [], True

        # Reconstruct step list: [(next_r, next_c, dir_needed), ...]
        steps = []
        curr = target
        while curr != start and curr in came_from and came_from[curr] is not None:
            pr, pc, d = came_from[curr]
            steps.append((curr[0], curr[1], d))
            curr = (pr, pc)
        steps.reverse()
        return steps, going_to_finish

    def step_section2_maze(self):
        """
        Continuous-motion Micromouse controller:
        Cruises non-stop through straight corridors, only stopping at cell centers where a 90/180 turn is required.
        """
        omega_z = self.gyro.getValues()[2]

        if self.maze_substate == "SCAN_AND_DECIDE":
            self.scan_current_cell(self.curr_r, self.curr_c)
            steps, going_to_finish = self.find_path_to_next_target()

            if not steps and going_to_finish:
                print(">>> ALL CELLS EXPLORED & INSIDE END CELL! Stopping to activate winning LED...")
                self.maze_substate = "FINAL_STOP"
                self.stop_timer = 0
                return 0.0, 0.0

            next_r, next_c, next_dir = steps[0]
            self.next_r = next_r
            self.next_c = next_c
            self.next_dir = next_dir

            if next_dir == self.curr_dir:
                # Same direction! Glide continuously into the next cell without stopping!
                self.maze_substate = "CRUISE_CORRIDOR"
            else:
                # Need a 90 or 180 deg turn: center cleanly and pivot
                self.maze_substate = "TURN"

        if self.maze_substate == "TURN":
            target_yaw = DIR_YAW[self.next_dir]
            err = wrap_angle(target_yaw - self.yaw)
            if abs(err) < 0.045:  # Within ~2.5 deg
                self.curr_dir = self.next_dir
                self.maze_substate = "CRUISE_CORRIDOR"
            else:
                turn_spd = max(-3.8, min(3.8, 4.2 * err - 0.15 * omega_z))
                if 0 < turn_spd < 0.4:
                    turn_spd = 0.4
                elif -0.4 < turn_spd < 0:
                    turn_spd = -0.4
                return -turn_spd, turn_spd

        if self.maze_substate == "CRUISE_CORRIDOR":
            tx, ty = self.cell_to_world(self.next_r, self.next_c)
            dx = tx - self.x
            dy = ty - self.y
            dist_to_target = math.hypot(dx, dy)

            # Project remaining distance along current heading
            heading_vec_x = math.cos(DIR_YAW[self.curr_dir])
            heading_vec_y = math.sin(DIR_YAW[self.curr_dir])
            along_dist = dx * heading_vec_x + dy * heading_vec_y

            # Did we reach the center trigger zone of (next_r, next_c)?
            if along_dist <= 0.015 or dist_to_target <= 0.022:
                self.curr_r = self.next_r
                self.curr_c = self.next_c
                # Immediately scan the new cell and check if the NEXT step after this is also straight!
                self.scan_current_cell(self.curr_r, self.curr_c)
                steps, going_to_finish = self.find_path_to_next_target()

                if not steps and going_to_finish:
                    print(">>> EXPLORATION COMPLETE! Parked in End Cell.")
                    self.maze_substate = "FINAL_STOP"
                    self.stop_timer = 0
                    return 0.0, 0.0

                nr, nc, ndir = steps[0]
                self.next_r, self.next_c, self.next_dir = nr, nc, ndir

                if ndir != self.curr_dir:
                    # We need to turn at this cell center -> switch to TURN
                    self.maze_substate = "TURN"
                    return 0.0, 0.0
                else:
                    # Keep cruising straight without any pause!
                    tx, ty = self.cell_to_world(self.next_r, self.next_c)
                    dx = tx - self.x
                    dy = ty - self.y

            # Peek ahead: will we need to turn or stop at (next_r, next_c)?
            # If there is a front wall approaching (< 0.14m), gently taper speed so turn stops dead-center
            d_front = self.ds['ds_front'].getValue() / 1000.0
            d_left = self.ds['ds_left'].getValue() / 1000.0
            d_right = self.ds['ds_right'].getValue() / 1000.0

            base_speed = 0.82 * MAX_SPEED
            if d_front < 0.18:
                # Approaching a wall in the target cell -> decelerate smoothly to cell center
                base_speed = max(0.28 * MAX_SPEED, min(base_speed, (dist_to_target / 0.15) * base_speed))

            # Corridor centering + heading PD control
            desired_yaw = math.atan2(dy, dx)
            heading_err = wrap_angle(desired_yaw - self.yaw)

            # Side-wall centering bias if walls exist on left/right
            wall_steer = 0.0
            if d_left < 0.16 and d_right < 0.16:
                wall_steer = 4.0 * (d_left - d_right)
            elif d_left < 0.15:
                wall_steer = 4.0 * (d_left - 0.094)
            elif d_right < 0.15:
                wall_steer = -4.0 * (d_right - 0.094)

            turn_cmd = 3.2 * heading_err + wall_steer - 0.15 * omega_z
            l_spd = max(-MAX_SPEED, min(MAX_SPEED, base_speed - turn_cmd))
            r_spd = max(-MAX_SPEED, min(MAX_SPEED, base_speed + turn_cmd))
            return l_spd, r_spd

        if self.maze_substate == "FINAL_STOP":
            self.stop_timer += 1
            # Wait 10 steps (0.16 seconds) at zero velocity to guarantee full stop before lighting LED
            if self.stop_timer == 10:
                print("==========================================================")
                print(f"FINAL MAZE TALLY -> BLUE TILES: {self.blue_count} | GREEN TILES: {self.green_count}")
                if self.blue_count > self.green_count:
                    self.led_blue.set(1)
                    self.led_green.set(0)
                    print(">>> MAJORITY COLOR: BLUE -> Activated led_blue! <<<")
                else:
                    self.led_green.set(1)
                    self.led_blue.set(0)
                    print(">>> MAJORITY COLOR: GREEN -> Activated led_green! <<<")
                print("==========================================================")
            return 0.0, 0.0

        return 0.0, 0.0

    # ==================================================================
    # Main Simulation Loop
    # ==================================================================
    def run(self):
        self.robot.step(TIME_STEP)
        self.update_odometry()
        self.update_map_from_sensors()

        while self.robot.step(TIME_STEP) != -1:
            self.step_count += 1
            self.update_odometry()

            # ----------------------------------------------------------
            # PHASE 1: SECTION 1 OBSTACLE AVOIDANCE & TRANSITION ENTRY
            # ----------------------------------------------------------
            if self.state in ("SECTION1_TO_GATE", "ENTERING_MAZE"):
                self.update_map_from_sensors()

                if self.state == "SECTION1_TO_GATE":
                    if math.hypot(self.x - self.gate_approach_goal[0], self.y - self.gate_approach_goal[1]) < 0.08:
                        print(">>> Reached Gate Approach! Gliding through Transition Chamber into Maze (1,1)...")
                        self.state = "ENTERING_MAZE"
                        self.path = []

                elif self.state == "ENTERING_MAZE":
                    # Check if we reached the center of Maze Cell (r=0, c=0) at (0.22, 1.455)
                    if math.hypot(self.x - self.maze_entry_goal[0], self.y - self.maze_entry_goal[1]) < 0.035:
                        print(f">>> Entered Maze Cell (1, 1) at ({self.x:.3f}, {self.y:.3f})! "
                              f"Starting Continuous Maze Exploration...")
                        self.state = "SECTION2_MAZE"
                        self.curr_r = 0
                        self.curr_c = 0
                        self.curr_dir = 0  # Facing North (+Y)
                        self.next_dir = 0
                        self.maze_substate = "SCAN_AND_DECIDE"

                if self.state in ("SECTION1_TO_GATE", "ENTERING_MAZE"):
                    if self.step_count % 8 == 1 or not self.path:
                        goal = (
                            self.gate_approach_goal if self.state == "SECTION1_TO_GATE"
                            else self.maze_entry_goal
                        )
                        self.path = self.plan_astar(goal[0], goal[1])

                    l_spd, r_spd = self.compute_section1_speeds()
                    self.left_motor.setVelocity(l_spd)
                    self.right_motor.setVelocity(r_spd)

            # ----------------------------------------------------------
            # PHASE 2: SECTION 2 CONTINUOUS MAZE EXPLORATION
            # ----------------------------------------------------------
            elif self.state == "SECTION2_MAZE":
                l_spd, r_spd = self.step_section2_maze()
                self.left_motor.setVelocity(l_spd)
                self.right_motor.setVelocity(r_spd)

                if self.step_count % 30 == 0 and self.maze_substate != "FINAL_STOP":
                    visited_cnt = sum(sum(1 for v in row if v) for row in self.visited)
                    print(
                        f"[MAZE {self.maze_substate}] Cell=(r={self.curr_r+1}, c={self.curr_c+1}) "
                        f"Dir={DIR_NAMES[self.curr_dir]} | Visited={visited_cnt}/36 "
                        f"| Blue={self.blue_count} Green={self.green_count}"
                    )


if __name__ == "__main__":
    controller = PeraBotsController()
    controller.run()