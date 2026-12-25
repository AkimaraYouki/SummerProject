#!/usr/bin/env python3
"""Optional desktop ROS 2 observer. Control and watchdog do not depend on DDS."""
import json
import os
from pathlib import Path
import time


def main():
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import Twist
    from sensor_msgs.msg import Imu, JointState
    from std_msgs.msg import String
    rclpy.init()
    class Observer(Node):
        def __init__(self):
            super().__init__('duck_operations')
            self.status = self.create_publisher(String,'/duck/status',1)
            self.cmd = self.create_publisher(Twist,'/duck/cmd_vel',1)
            self.joints = self.create_publisher(JointState,'/duck/joint_states',1)
            self.imu = self.create_publisher(Imu,'/duck/imu/data',1)
            self.create_timer(0.1,self.tick)

        def tick(self):
            try:
                p = Path(f'/tmp/duck-desktop-status-{os.getuid()}.json')
                s = json.loads(p.read_text())
                if time.monotonic_ns()-s['mono_ns'] > 1_000_000_000:
                    s = {'mode':'RELAY_LOST','command':[0,0,0],'link_ok':False}
            except (OSError,ValueError,KeyError):
                s = {'mode':'RELAY_LOST','command':[0,0,0],'link_ok':False}
            self.status.publish(String(data=json.dumps(s)))
            m = Twist();m.linear.x,m.linear.y,m.angular.z = map(float,s['command'])
            self.cmd.publish(m)
            st = s.get('receiver',{}).get('status',{}) if s.get('link_ok') else {}
            stamp = self.get_clock().now().to_msg()
            if 'position' in st:
                names = ['left_hip_yaw','left_hip_roll','left_hip_pitch','left_knee','left_ankle',
                         'neck_pitch','head_pitch','head_yaw','head_roll',
                         'right_hip_yaw','right_hip_roll','right_hip_pitch','right_knee','right_ankle']
                j = JointState();j.header.stamp=stamp;j.name=names
                j.position=list(map(float,st['position']));j.velocity=list(map(float,st['velocity']))
                self.joints.publish(j)
            if 'gyro' in st:
                m = Imu();m.header.stamp=stamp;m.header.frame_id='base_link'
                m.orientation_covariance[0]=-1.0
                m.angular_velocity.x,m.angular_velocity.y,m.angular_velocity.z=map(float,st['gyro'])
                m.linear_acceleration.x,m.linear_acceleration.y,m.linear_acceleration.z=map(float,st['accel'])
                self.imu.publish(m)
    node = Observer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
