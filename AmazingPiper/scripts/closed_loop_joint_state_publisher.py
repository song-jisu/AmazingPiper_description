#!/usr/bin/env python3
"""Visualization only: solve passive hand loop coordinates and publish joint states."""
from pathlib import Path
import sys
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from ament_index_python.packages import get_package_share_directory
sys.path.insert(0,str(Path(__file__).resolve().parent))
from kinematics import HandKinematics

class StatePublisher(Node):
    def __init__(self):
        super().__init__('amazing_piper_pose_publisher')
        default=Path(get_package_share_directory('amazing_piper_description'))/'config/hand_kinematics.json'
        path=self.declare_parameter('kinematics_file',str(default)).value
        self.hand=HandKinematics(path);self.arm={f'joint{i}':0. for i in range(1,7)}
        self.target=dict(self.hand.motor_state);self.states,info=self.hand.solve({})
        self.dirty=False;self.warned=False
        if not info['converged']:raise RuntimeError('Initial hand loop pose did not converge')
        self.publisher=self.create_publisher(JointState,'/joint_states',10)
        self.create_subscription(JointState,'/amazing_piper/command_joint_states',self.command,10)
        self.create_timer(.05,self.publish)
    def command(self,message):
        changed=False
        for name,value in zip(message.name,message.position):
            if name in self.arm:self.arm[name]=float(value)
            if name in self.target and abs(self.target[name]-value)>1e-10:
                self.target[name]=float(value);changed=True
        self.dirty|=changed
    def publish(self):
        if self.dirty:
            # Continue toward target in small motor steps to stay on the same loop branch.
            step={n:v+max(-.025,min(.025,self.target[n]-v)) for n,v in self.hand.motor_state.items()}
            states,info=self.hand.solve(step)
            if info['converged']:
                self.states=states;self.warned=False
                self.dirty=any(abs(self.target[n]-v)>1e-8 for n,v in self.hand.motor_state.items())
            else:
                self.dirty=False
                if not self.warned:self.get_logger().warning('Hand loop pose failed to close; holding the last valid hand state.');self.warned=True
        states={**self.arm,**self.states};message=JointState();message.header.stamp=self.get_clock().now().to_msg();message.name=list(states);message.position=list(states.values());self.publisher.publish(message)

def main():
    rclpy.init();node=StatePublisher()
    try:rclpy.spin(node)
    finally:node.destroy_node();rclpy.shutdown()
if __name__=='__main__':main()
