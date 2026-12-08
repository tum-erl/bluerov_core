import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'bluerov_core'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # Προσθήκες για τα launch, config και urdf αρχεία:
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*')),
        (os.path.join('share', package_name, 'urdf'), glob('urdf/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='root',
    maintainer_email='root@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'bluerov_system = bluerov_core.system_container:main',
            'record_data = bluerov_core.offline_tools.record_data_node:main',
            'replay_data = bluerov_core.offline_tools.replay_data_node:main',
            'cov_matrix = bluerov_core.vis_cov_matrix:main',
            'depth_node = bluerov_core.depth_node:main',
        ],
    },
)