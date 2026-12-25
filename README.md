# Ralphy Boy: PeraBots 2026 Phase 1 (Simulation)

Webots controller for the elimination round of PeraBots 2026, University Category. A small two-wheeled robot crosses an obstacle field, enters a maze, explores it while counting coloured tiles, and reports the majority colour.

This is the simulation stage. The firmware for the physical robot that won the final is in [ralphyboy-perabots-2026](https://github.com/shynim/ralphyboy-perabots-2026).

![Competition arena in Webots](docs/arena.jpg)

## How it works

**Section 1: obstacle field**
- Wheel encoders and an IMU track the robot's pose.
- Eleven distance sensors fill a 2 cm occupancy grid as the robot moves.
- A* plans a path across the grid and replans continuously. Cells near obstacles cost more, so paths keep their distance.

**Section 2: maze**
- The maze is a 9 × 4 grid of 25 cm cells, and walls are recorded as they are seen.
- Breadth-first search picks the nearest unvisited cell until every reachable cell has been explored.
- A downward-facing camera classifies each floor tile as red, green, blue, black or white. A red tile marks the end cell.
- The robot then drives to the end cell and lights its blue or green LED for whichever colour appeared more often.

## Robot

| Device | Use |
|---|---|
| 2 motors with encoders | Differential drive and odometry |
| IMU and gyro | Heading and turn damping |
| 11 distance sensors (1.5 m range) | Obstacle mapping and wall detection |
| 8 × 8 ground camera | Floor tile colour |
| Blue and green LEDs | Final answer |

## Running it

1. Install [Webots R2025a](https://cyberbotics.com) and Python 3. The controller only uses the standard library.
2. Open `worlds/Arena.wbt`.
3. Press play. Progress and the final tile count are printed to the console.

## Repository layout

| Path | Contents |
|---|---|
| `controllers/main_controller/` | The robot controller |
| `protos/` | Arena, obstacle and robot models |
| `worlds/Arena.wbt` | The simulation world |

## Author

Nimesh Muthunayaka
