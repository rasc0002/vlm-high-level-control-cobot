#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from ur_msgs.srv import SetIO
import time

class RG6Gripper(Node):
    def __init__(self):
        super().__init__('rg6_gripper')
        self._client = self.create_client(SetIO, '/io_and_status_controller/set_io')
        while not self._client.wait_for_service(timeout_sec=5.0):
            self.get_logger().info('Waiting for SetIO service...')
        self.get_logger().info('✓ RG6 ready via IO')

    def _set_pin(self, value: bool):
        req = SetIO.Request()
        req.fun = 1   # digital output
        req.pin = 0   # configurable DO 0
        req.state = 1.0 if value else 0.0
        self._client.call_async(req)

    def open(self):
        self._set_pin(True)
        self.get_logger().info('→ Gripper opening')

    def close(self):
        self._set_pin(False)
        self.get_logger().info('→ Gripper closing')

def main():
    rclpy.init()
    gripper = RG6Gripper()
    gripper.close()    # set DO0 LOW → prev becomes 0, no trigger
    time.sleep(2.0)
    gripper.open()
    time.sleep(3.0)
    gripper.close()
    time.sleep(2.0)
    rclpy.shutdown()


if __name__ == '__main__':
    main()
