from setuptools import setup

package_name = 'yolo_to_world'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[('share/ament_index/resource_index/packages', [f'resource/{package_name}']),
                ('share/' + package_name, ['package.xml'])],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='kaoru',
    maintainer_email='',
    description='YOLO detect to 3D point publisher',
    license='',
    entry_points={
        'console_scripts': [
            'yolo_to_world = yolo_to_world.yolo_to_world_node:main',
        ],
    },
)
