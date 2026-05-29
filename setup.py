from setuptools import find_packages, setup

package_name = 'vlm_bridge'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='rapha',
    maintainer_email='rapha@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
          'trigger_server = vlm_bridge.server:main',
          "moveitpy_ur_smoketest = vlm_bridge.moveitpy_ur_smoketest:main",
          "move_to_pose_server = vlm_bridge.move_to_pose_server:main",
          'gripper_service_node = vlm_bridge.gripper_service_node:main',
        ],
    },
)
