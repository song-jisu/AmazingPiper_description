# Third-party model attribution

- Piper link meshes and arm URDF: AgileX Robotics / piper_ros (noetic), supplied local copies. MIT; see piper_ros_LICENSE. The source joint frames and limits are retained; mesh URIs and link names are changed.
- Piper receiver mesh: AgileX Robotics / open_piper_description, commit 1b9077c4fca0141783dfdd621242eb4a0efcb6aa. MIT; see open_piper_description_LICENSE. Extracted one connected component of open_piper600_d435/part_05_arm.stl, transformed to tool-seat coordinates, and mounted using six lower holes and four radial screw axes.
- Right Amazing Hand: Pollen Robotics / AmazingHand, https://github.com/pollen-robotics/AmazingHand. Source software Apache-2.0 (AmazingHand_LICENSE); mechanical design CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/), as stated in the supplied project README. The meshes retain source geometry. MJCF body/joint data were converted to a URDF tree, ball joints expanded to Euler hinges, names prefixed, and closed-loop position constraints recorded for a separate visualization solver. The adapter incorporates the supplied Hand base geometry.
- The open adapter and merged description were generated for this workspace. Geometry changes include an open frame, board rests, 10 x 5 mm cable outlet, and radial screw axes at z=-4 mm. No upstream endorsement is implied.

Upstream documentation describes the models as visualization/prototype resources; this package does not imply hardware calibration or validated dynamics.

- Exterior right-hand palm and dorsal covers added from the supplied AmazingHand CAD STL files (R-Palm_Shell and R-Top_Shell), CC BY 4.0. The source shapes are retained, scaled from mm to m in URDF and placed using the source hand-plate CAD frame.
