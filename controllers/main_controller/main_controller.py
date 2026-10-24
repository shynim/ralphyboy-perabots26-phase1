"""
main_controller.py - PeraBots 2026 University Category
Phase 1: IMU + Wheel Encoder Localization & Online Occupancy Grid A* Navigation
"""

from controller import Robot
import math
import heapq

TIME_STEP = 16
MAX_SPEED = 6.28  # rad/s (safe high speed for 2cm wheels)

# Robot physical constants (from TwoWheelRobot.proto)
WHEEL_RADIUS = 0.02
AXLE_LENGTH = 0.064
AXLE_OFFSET_X = 0.012  # Wheel axle is at X = +0.012m in robot frame

# Initial robot origin pose from Arena.wbt
START_ORIGIN_X = 2.26866
START_ORIGIN_Y = 0.159772
START_YAW = 2.323564

# Occupancy Grid parameters (2cm resolution covering Section 1 + Transition Zone)
GRID_RES = 0.02
GRID_W = int(round(2.44 / GRID_RES)) + 1  # 123 columns (X: 0.00 to 2.44m)
GRID_H = int(round(1.36 / GRID_RES)) + 1  # 69 rows    (Y: 0.00 to 1.36m)

# Cell states
FREE = 0
HARD_OBS = 2
RAW_HIT = 3


def wrap_angle(angle):
    """Wrap angle to (-pi, pi]."""
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle <= -math.pi:
        angle += 2.0 * math.pi
    return angle


class NavigatorController:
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

        # 5. LEDs (must stay OFF until end of Section 2)
        self.led_blue = self.robot.getDevice('led_blue')
        self.led_green = self.robot.getDevice('led_green')
        self.led_blue.set(0)
        self.led_green.set(0)

        # 6. 11-Beam Distance Sensor Array
        # Each entry: (name, proto_x, proto_y, mount_angle_rad)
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

        # Odometry state (tracks wheel axle midpoint in world coordinates)
        self.yaw = START_YAW
        self.x = START_ORIGIN_X + AXLE_OFFSET_X * math.cos(START_YAW)
        self.y = START_ORIGIN_Y + AXLE_OFFSET_X * math.sin(START_YAW)
        self.prev_left_enc = None
        self.prev_right_enc = None

        # Occupancy Grid & Cost Grid
        self.grid = [[FREE for _ in range(GRID_H)] for _ in range(GRID_W)]
        self.soft_cost = [[0.0 for _ in range(GRID_H)] for _ in range(GRID_W)]
        self._init_static_arena_walls()

        # Section 1 Navigation State
        self.state = "SECTION1_TO_GATE"
        self.gate_approach_goal = (0.22, 1.10)
        self.transition_goal = (0.22, 1.32)
        self.path = []
        self.step_count = 0

    # ------------------------------------------------------------------
    # Occupancy Grid Setup & Sensor Mapping
    # ------------------------------------------------------------------
    def world_to_grid(self, wx, wy):
        gx = int(round(wx / GRID_RES))
        gy = int(round(wy / GRID_RES))
        gx = max(0, min(GRID_W - 1, gx))
        gy = max(0, min(GRID_H - 1, gy))
        return gx, gy

    def grid_to_world(self, gx, gy):
        return gx * GRID_RES, gy * GRID_RES

    def _mark_obstacle_cell(self, cx, cy, hard_radius_cells=3, soft_radius_cells=5):
        """Inflate obstacle point by hard safety radius (6cm) and soft buffer (10cm)."""
        if not (0 <= cx < GRID_W and 0 <= cy < GRID_H):
            return
        if self.grid[cx][cy] == RAW_HIT:
            return  # Already processed this exact hit cell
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
                        # Soft cost tapers off with distance
                        penalty = 5.0 * (1.0 - math.sqrt(dist_sq) / (soft_radius_cells + 1))
                        if penalty > self.soft_cost[nx][ny]:
                            self.soft_cost[nx][ny] = penalty

    def _init_static_arena_walls(self):
        """Pre-load the outer walls of Section 1 and the Transition Chamber."""
        # Bottom wall (Y = 0)
        for gx in range(GRID_W):
            self._mark_obstacle_cell(gx, 0, hard_radius_cells=2, soft_radius_cells=3)
        # Left (X = 0) and Right (X = 2.44) walls of Section 1
        for gy in range(int(round(1.22 / GRID_RES)) + 1):
            self._mark_obstacle_cell(0, gy, hard_radius_cells=2, soft_radius_cells=3)
            self._mark_obstacle_cell(GRID_W - 1, gy, hard_radius_cells=2, soft_radius_cells=3)

        # Top wall of Section 1 (Y = 1.22m), leaving the gate open at X in [0.101, 0.339]
        gy_top = int(round(1.22 / GRID_RES))
        for gx in range(GRID_W):
            wx = gx * GRID_RES
            if wx <= 0.10 or wx >= 0.34:
                self._mark_obstacle_cell(gx, gy_top, hard_radius_cells=2, soft_radius_cells=3)

        # Transition chamber side walls (X = 0.095 and X = 0.345 for Y in [1.22, 1.36])
        gx_left_cham = int(round(0.095 / GRID_RES))
        gx_right_cham = int(round(0.345 / GRID_RES))
        for gy in range(gy_top, GRID_H):
            self._mark_obstacle_cell(gx_left_cham, gy, hard_radius_cells=2, soft_radius_cells=2)
            self._mark_obstacle_cell(gx_right_cham, gy, hard_radius_cells=2, soft_radius_cells=2)

    def update_odometry(self):
        """Fuse IMU exact yaw with wheel encoder forward displacement."""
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

    def update_map_from_sensors(self):
        """Project all 11 laser rangefinder rays into global coordinates."""
        cos_y = math.cos(self.yaw)
        sin_y = math.sin(self.yaw)

        for name, px, py, mount_ang in self.sensor_specs:
            val = self.ds[name].getValue()
            dist = val / 1000.0  # meters (max 1.5m)

            if dist < 1.42:  # Valid hit
                # Sensor position relative to wheel axle midpoint
                rx = px - AXLE_OFFSET_X
                ry = py
                sx = self.x + rx * cos_y - ry * sin_y
                sy = self.y + rx * sin_y + ry * cos_y

                ray_ang = self.yaw + mount_ang
                hx = sx + dist * math.cos(ray_ang)
                hy = sy + dist * math.sin(ray_ang)

                # Only map hits inside Section 1 / Transition bounds
                if 0.02 <= hx <= 2.42 and 0.02 <= hy <= 1.20:
                    gx, gy = self.world_to_grid(hx, hy)
                    self._mark_obstacle_cell(gx, gy, hard_radius_cells=3, soft_radius_cells=5)

    # ------------------------------------------------------------------
    # 8-Connected A* Path Planner
    # ------------------------------------------------------------------
    def plan_astar(self, goal_wx, goal_wy):
        start_gx, start_gy = self.world_to_grid(self.x, self.y)
        goal_gx, goal_gy = self.world_to_grid(goal_wx, goal_wy)

        # Ensure start cell itself is never locked if robot gets slightly close to an inflated margin
        open_heap = []
        heapq.heappush(open_heap, (0.0, start_gx, start_gy))
        came_from = {}
        g_score = {(start_gx, start_gy): 0.0}

        neighbors = [
            (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (-1, -1, 1.4142)
        ]

        while open_heap:
            _, cx, cy = heapq.heappop(open_heap)
            if (cx, cy) == (goal_gx, goal_gy):
                # Reconstruct path in world coordinates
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

                # Allow stepping out of start area even if inside inflation zone
                dist_from_start_sq = (nx - start_gx) ** 2 + (ny - start_gy) ** 2
                if self.grid[nx][ny] >= HARD_OBS and dist_from_start_sq > 4:
                    continue

                cell_penalty = self.soft_cost[nx][ny]
                if self.grid[nx][ny] >= HARD_OBS:
                    cell_penalty += 30.0  # Emergency escape cost if robot is already near wall

                tentative_g = g_score[(cx, cy)] + move_cost + cell_penalty
                if tentative_g < g_score.get((nx, ny), float('inf')):
                    came_from[(nx, ny)] = (cx, cy)
                    g_score[(nx, ny)] = tentative_g
                    h = math.hypot(goal_gx - nx, goal_gy - ny)
                    heapq.heappush(open_heap, (tentative_g + h, nx, ny))

        return [(goal_wx, goal_wy)]

    # ------------------------------------------------------------------
    # Pure Pursuit Path Follower + Reactive Obstacle Avoidance
    # ------------------------------------------------------------------
    def compute_wheel_speeds(self):
        # Pick lookahead waypoint ~16cm ahead along A* path
        target_wx, target_wy = self.gate_approach_goal if self.state == "SECTION1_TO_GATE" else self.transition_goal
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

        # Check front/diagonal distance sensors for immediate close-range repulsion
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

        # If large heading error (> 45 deg) or obstacle very close ahead (< 9cm), pivot in place
        if abs(heading_err) > 0.78 or min_front < 0.09:
            v_fwd = 0.0
            turn_cmd = 3.5 * heading_err - 0.15 * omega_z
            if min_front < 0.09 and abs(heading_err) < 0.3:
                # Pivot toward the clearer side
                turn_cmd = 2.5 if (d_fl25 + d_fl40) > (d_fr25 + d_fr40) else -2.5
        else:
            # Smooth forward cruise with PD steering
            speed_scale = max(0.25, math.cos(heading_err))
            if min_front < 0.22:
                speed_scale *= max(0.3, (min_front - 0.08) / 0.14)
            v_fwd = 0.80 * MAX_SPEED * speed_scale
            turn_cmd = 3.2 * heading_err + repulse_turn - 0.15 * omega_z

        left_spd = max(-MAX_SPEED, min(MAX_SPEED, v_fwd - turn_cmd))
        right_spd = max(-MAX_SPEED, min(MAX_SPEED, v_fwd + turn_cmd))
        return left_spd, right_spd

    def get_floor_color(self):
        """Return average (R, G, B) from the 8x8 downward camera."""
        img = self.cam.getImage()
        r = self.cam.imageGetRed(img, 8, 4, 4)
        g = self.cam.imageGetGreen(img, 8, 4, 4)
        b = self.cam.imageGetBlue(img, 8, 4, 4)
        return r, g, b

    def run(self):
        # Step once to initialize sensors
        self.robot.step(TIME_STEP)
        self.update_odometry()
        self.update_map_from_sensors()

        while self.robot.step(TIME_STEP) != -1:
            self.step_count += 1
            self.update_odometry()
            self.update_map_from_sensors()
            r, g, b = self.get_floor_color()

            # State transitions for Section 1 -> Transition Chamber -> Section 2 Maze
            if self.state == "SECTION1_TO_GATE":
                if math.hypot(self.x - self.gate_approach_goal[0], self.y - self.gate_approach_goal[1]) < 0.08:
                    print(">>> Reached Gate Approach! Entering Transition Chamber...")
                    self.state = "ENTERING_TRANSITION"
                    self.path = []

            elif self.state == "ENTERING_TRANSITION":
                # Check if we crossed the Red transition tile onto the Black Section 2 floor (Y > 1.30)
                if self.y >= 1.30 and r < 30 and g < 30 and b < 30:
                    print(f">>> Entered Section 2 Maze at Pose: X={self.x:.3f}, Y={self.y:.3f}, Yaw={math.degrees(self.yaw):.1f} deg")
                    self.state = "SECTION2_READY"

            if self.state == "SECTION2_READY":
                self.left_motor.setVelocity(0.0)
                self.right_motor.setVelocity(0.0)
                if self.step_count % 30 == 0:
                    print("Holding at Section 2 Entrance - Ready for Maze Exploration!")
                continue

            # Replan A* every 8 steps (128ms)
            if self.step_count % 8 == 1 or not self.path:
                goal = self.gate_approach_goal if self.state == "SECTION1_TO_GATE" else self.transition_goal
                self.path = self.plan_astar(goal[0], goal[1])

            l_spd, r_spd = self.compute_wheel_speeds()
            self.left_motor.setVelocity(l_spd)
            self.right_motor.setVelocity(r_spd)

            if self.step_count % 25 == 0:
                print(
                    f"[{self.state}] Pose=({self.x:.2f}, {self.y:.2f}, {math.degrees(self.yaw):.1f}deg) "
                    f"| Waypts={len(self.path)} | FloorRGB=({r},{g},{b})"
                )


if __name__ == "__main__":
    nav = NavigatorController()
    nav.run()