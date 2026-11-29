"""Robot-only kinematics from the public UR12e links and palm calibration."""

import mujoco

BASE_Z = .187
HOME_Q = (-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, .615173307)
GOAL_Q = (-.5729, -1.8367, 1.9775, -1.9350, -1.1251, -.8625935718910689)


def arm_model():
    # Fixed flange and tool0 rotations cancel. Static mass is required to
    # compile moving links, but the controller uses only FK and Jacobians.
    links = (
        ("shoulder_link", "0 0 .1807", "1 0 0 0", 6.28319),
        ("upper_arm_link", "0 0 0", "1 1 0 0", 6.28319),
        ("forearm_link", "-.6127 0 0", "1 0 0 0", 2.792526803190927),
        ("wrist_1_link", "-.57155 0 .17415", "1 0 0 0", 6.28319),
        ("wrist_2_link", "0 -.11985 -2.45816e-11", "1 1 0 0", 6.28319),
        ("wrist_3_link", "0 .11655 -2.39048e-11", "1 -1 0 0", 6.28319),
    )
    chain = ['<mujoco><compiler angle="radian"/><worldbody>',
             f'<body name="base_link" pos="0 0 {BASE_Z}">'
             '<body quat="0 0 0 1">']
    for name, pos, quat, limit in links:
        chain.append(f'<body name="{name}" pos="{pos}" quat="{quat}">'
                     f'<joint axis="0 0 1" range="{-limit} {limit}"/>'
                     '<inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>')
    chain.extend(['<body name="tool0"><body pos="0 0 .0314" quat=".19509032201612833 0 0 '
                  '.9807852804032304"><site name="gripperframe" '
                  'pos="0 0 .1" quat="1 0 0 -1"/></body></body>',
                  '</body>' * (len(links) + 2), '</worldbody></mujoco>'])
    return mujoco.MjModel.from_xml_string(''.join(chain))
