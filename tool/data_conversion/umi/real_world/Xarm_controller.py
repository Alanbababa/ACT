import os
import time
import enum
import multiprocessing as mp
from multiprocessing.managers import SharedMemoryManager
import scipy.interpolate as si
import scipy.spatial.transform as st
import numpy as np

from tool.data_conversion.umi.shared_memory.shared_memory_queue import (
    SharedMemoryQueue, Empty)
from tool.data_conversion.umi.shared_memory.shared_memory_ring_buffer import SharedMemoryRingBuffer
from tool.data_conversion.umi.common.pose_trajectory_interpolator import PoseTrajectoryInterpolator
from tool.data_conversion.diffusion_policy.common.precise_sleep import precise_wait
from BestMan_Xarm.RoboticsToolBox.Bestman_real_xarm6 import *
from scipy.spatial.transform import Rotation

class Command(enum.Enum):
    STOP = 0
    SERVOL = 1
    SCHEDULE_WAYPOINTS = 2

def rpy_to_pos_rotvec(pose):
    pos = pose[:3]
    rot = pose[3:]
    r = Rotation.from_euler('xyz', rot, degrees=False)
    rot_vec = r.as_rotvec()  
    return np.concatenate([pos, rot_vec]).tolist()

def rotvec_to_pos_rpy(pose):
    pos = pose[:3]
    rot_vec = pose[3:]
    r = Rotation.from_rotvec(rot_vec)
    rpy = r.as_euler('xyz', degrees=False)
    return np.concatenate([pos, rpy]).tolist()


class XarmController(mp.Process):
    """
    To ensure sending command to the robot with predictable latency
    this controller need its separate process (due to python GIL)
    """


    def __init__(self,
            shm_manager: SharedMemoryManager, 
            robot_ip, 
            frequency=250, 
            lookahead_time=0.1, 
            gain=300,
            max_pos_speed=0.25, # 5% of max speed
            max_rot_speed=0.16, # 5% of max speed
            launch_timeout=3,
            tcp_offset_pose=None,
            payload_mass=None,
            payload_cog=None,
            joints_init=None,
            joints_init_speed=1.05,
            soft_real_time=False,
            verbose=False,
            robot_receive_keys=None,
            gripper_receive_keys=None,
            get_max_k=None,
            receive_latency=0.0,
            move_max_speed=200
            ):
        """
        frequency: CB2=125, UR3e=500
        lookahead_time: [0.03, 0.2]s smoothens the trajectory with this lookahead time
        gain: [100, 2000] proportional gain for following target position
        max_pos_speed: m/s
        max_rot_speed: rad/s
        tcp_offset_pose: 6d pose
        payload_mass: float
        payload_cog: 3d position, center of gravity
        soft_real_time: enables round-robin scheduling and real-time priority
            requires running scripts/rtprio_setup.sh before hand.

        """
        # verify
        assert 0 < frequency <= 500
        assert 0.03 <= lookahead_time <= 0.2
        assert 100 <= gain <= 2000
        assert 0 < max_pos_speed
        assert 0 < max_rot_speed
        if tcp_offset_pose is not None:
            tcp_offset_pose = np.array(tcp_offset_pose)
            assert tcp_offset_pose.shape == (6,)
        if payload_mass is not None:
            assert 0 <= payload_mass <= 5
        if payload_cog is not None:
            payload_cog = np.array(payload_cog)
            assert payload_cog.shape == (3,)
            assert payload_mass is not None
        if joints_init is not None:
            joints_init = np.array(joints_init)
            assert joints_init.shape == (6,)

        super().__init__(name="XarmController")
        self.robot_ip = robot_ip
        self.frequency = frequency
        self.lookahead_time = lookahead_time
        self.gain = gain
        self.max_pos_speed = max_pos_speed
        self.max_rot_speed = max_rot_speed
        self.launch_timeout = launch_timeout
        self.tcp_offset_pose = tcp_offset_pose
        self.payload_mass = payload_mass
        self.payload_cog = payload_cog
        self.joints_init = joints_init
        self.joints_init_speed = joints_init_speed
        self.soft_real_time = soft_real_time
        self.receive_latency = receive_latency
        self.verbose = verbose
        self.move_max_speed = move_max_speed

        self.robot = Bestman_Real_Xarm6('192.168.1.208', None, None)

        if get_max_k is None:
            get_max_k = int(frequency * 5)

        # build input queue
        example = {
            'cmd': Command.SERVOL.value,
            'target_pose': np.zeros((6,), dtype=np.float64),
            'duration': 0.0,
            'target_time': 0.0,
            'target_width': np.array(0.0, dtype=np.float64),
            'gripper_target_time': 0.0,
            'obs_timestamp': 0.0
        }
        input_queue = SharedMemoryQueue.create_from_examples(
            shm_manager=shm_manager,
            examples=example,
            buffer_size=256
        )

        # build ring buffer
        if robot_receive_keys is None:
            robot_receive_keys = [
                '_current_end_effector_pose',
                '_current_tcp_speed',
                '_current_joint_angles',
                '_current_joint_velocities',
            ]
        if gripper_receive_keys is None:
            gripper_receive_keys = [
                '_gripper_position_robotiq'
            ]

        
        example = dict()
        for key in robot_receive_keys:
            example[key] = np.array(getattr(self.robot, 'get'+key)())
        example['robot_receive_timestamp'] = time.time()
        example['robot_timestamp'] = time.time()
        for key in gripper_receive_keys:
            example[key] = np.array(getattr(self.robot, 'get'+key)())
        example['gripper_receive_timestamp'] = time.time()
        example['gripper_timestamp'] = time.time()
        ring_buffer = SharedMemoryRingBuffer.create_from_examples(
            shm_manager=shm_manager,
            examples=example,
            get_max_k=get_max_k,
            get_time_budget=0.2,
            put_desired_frequency=frequency
        )
        self.robot.robot.disconnect()
        self.ready_event = mp.Event()
        self.input_queue = input_queue
        self.ring_buffer = ring_buffer
        self.robot_receive_keys = robot_receive_keys
        self.gripper_receive_keys = gripper_receive_keys

        # ================ edited by liukehui =================
        
    
    # ========= launch method ===========
    def start(self, wait=True):
        super().start()
        if wait:
            self.start_wait()
        if self.verbose:
            print(f"[RTDEPositionalController] Controller process spawned at {self.pid}")

    def stop(self, wait=True):
        message = {
            'cmd': Command.STOP.value
        }
        self.input_queue.put(message)
        if wait:
            self.stop_wait()

    def start_wait(self):
        self.ready_event.wait(self.launch_timeout)
        assert self.is_alive()
    
    def stop_wait(self):
        self.join()
    
    @property
    def is_ready(self):
        return self.ready_event.is_set()

    # ========= context manager ===========
    def __enter__(self):
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
        
    # ========= command methods ============
    def servoL(self, pose, duration=0.1):
        """
        duration: desired time to reach pose
        """
        assert self.is_alive()
        assert(duration >= (1/self.frequency))
        pose = np.array(pose)
        assert pose.shape == (6,)

        message = {
            'cmd': Command.SERVOL.value,
            'target_pose': pose,
            'duration': duration
        }
        self.input_queue.put(message)
    
    def schedule_waypoints(self, pose, target_time, width, gripper_target_time, obs_timestamp):
        pose = np.array(pose)
        assert pose.shape == (6,)
        width = np.array(width)

        message = {
            'cmd': Command.SCHEDULE_WAYPOINTS.value,
            'target_pose': pose,
            'target_time': target_time,
            'target_width': width,
            'gripper_target_time':gripper_target_time,
            'obs_timestamp':obs_timestamp
        }
        self.input_queue.put(message)


    # ========= receive APIs =============
    def get_state(self, k=None, out=None):
        if k is None:
            return self.ring_buffer.get(out=out)
        else:
            return self.ring_buffer.get_last_k(k=k,out=out)
    
    def get_all_state(self):
        return self.ring_buffer.get_all()
    
    # ========= main loop in process ============
    def run(self):
        # enable soft real-time
        if self.soft_real_time:
            os.sched_setscheduler(
                0, os.SCHED_RR, os.sched_param(20))

        # start rtde
        robot_ip = self.robot_ip
        self.robot = Bestman_Real_Xarm6('192.168.1.208', None, None)
        self.robot.go_home(24)
        self.robot.open_gripper_robotiq()
        time.sleep(1)


        # try:
        if self.verbose:
            print(f"[RTDEPositionalController] Connect to robot: {robot_ip}")

        # set parameters
        # if self.tcp_offset_pose is not None:
        #     self.robot.move_end_effector_to_goal_pose(self.tcp_offset_pose)
        # if self.payload_mass is not None:
        #     if self.payload_cog is not None:
        #         assert self.robot.set_pay_load(self.payload_mass, self.payload_cog)
        
        # init pose
        # if self.joints_init is not None:
        #     assert self.robot.move_arm_to_joint_angles(self.joints_init, target_vel=self.joints_init_speed, target_acc=1.4)
        # main loop
        dt = 1. / self.frequency
        curr_pose = self.robot.get_current_end_effector_pose()
        curr_pose = rpy_to_pos_rotvec(np.array(curr_pose))
        # curr_pose[0] = curr_pose[0] + 0.09

       
        # use monotonic time to make sure the control loop never go backward
        curr_t = time.monotonic()
        last_waypoint_time = curr_t
        pose_interp = PoseTrajectoryInterpolator(
            times=[curr_t],
            poses=[curr_pose]
        )
        # print(curr_t)
        # print('________________test______________________________________')
        curr_width = self.robot.get_gripper_position_robotiq()
        pose_interp_gripper = PoseTrajectoryInterpolator(
            times=[curr_t],
            poses=[[curr_width,0,0,0,0,0]]
        )
        
        t_start = time.monotonic()
        iter_idx = 0
        keep_running = True
        while keep_running:
            # start control iteration
            # t_start = rtde_c.initPeriod()

            # send command to robot
            t_now = time.monotonic()
            # print(t_now)
            # print('________________________now__________________________')
            # diff = t_now - pose_interp.times[-1]
            # if diff > 0:
            #     print('extrapolate', diff)
            pose_command = pose_interp(t_now)
            target_width = pose_interp_gripper(t_now)[0]
            pose_command = rotvec_to_pos_rpy(pose_command)
            # print('pose_command:',pose_command)
            # print('target_width:', target_width)
            # print(t_now)
            # print(iter_idx)
            # print('777777777777777777777777777777777777777777')
            # print(time.monotonic())
            # print('______________________beforeMove__________________________')
            self.robot.move_end_effector_to_goal_pose(pose_command)
            # print(target_width)
            # print(type(target_width))
            self.robot.gripper_goto_robotiq(int(target_width), wait_motion = False)
            # print(time.monotonic())
            # print('_________________robotReceive_________________________')
            
            # update robot state
            state = dict()
            for key in self.robot_receive_keys:
                state[key] = np.array(getattr(self.robot, 'get'+key)())
            state['_current_end_effector_pose'] = rpy_to_pos_rotvec(np.array(state['_current_end_effector_pose']))
            state['_current_end_effector_pose'][0] = state['_current_end_effector_pose'][0] + 0.09  # add offset to the x axis
            t_recv = time.time()
            state['robot_receive_timestamp'] = t_recv
            state['robot_timestamp'] = t_recv - self.receive_latency
            for key in self.gripper_receive_keys:
                state[key] = np.array(getattr(self.robot, 'get'+key)())
            state['gripper_receive_timestamp'] = time.time()
            state['gripper_timestamp'] = time.time() - self.receive_latency
            self.ring_buffer.put(state)
            # print(time.monotonic())
            # print('____________________updateState_________________________')

            # fetch command from queue
            try:
                # process at most 1 command per cycle to maintain frequency
                commands = self.input_queue.get_k(1)
                n_cmd = len(commands['cmd'])
            except Empty:
                n_cmd = 0
            # print(time.monotonic())
            # print('_____________________getCommand_________________________')
            # execute commands
            for i in range(n_cmd):
                command = dict()
                for key, value in commands.items():
                    command[key] = value[i]
                cmd = command['cmd']
                if cmd == Command.STOP.value:
                    keep_running = False
                    # stop immediately, ignore later commands
                    break
                elif cmd == Command.SERVOL.value:
                    # since curr_pose always lag behind curr_target_pose
                    # if we start the next interpolation with curr_pose
                    # the command robot receive will have discontinouity 
                    # and cause jittery robot behavior.
                    target_pose = command['target_pose']
                    duration = float(command['duration'])
                    curr_time = t_now + dt
                    t_insert = curr_time + duration
                    pose_interp = pose_interp.drive_to_waypoint(
                        pose=target_pose,
                        time=t_insert,
                        curr_time=curr_time,
                        max_pos_speed=self.max_pos_speed,
                        max_rot_speed=self.max_rot_speed
                    )
                    last_waypoint_time = t_insert
                    if self.verbose:
                        print("[RTDEPositionalController] New pose target:{} duration:{}s".format(
                            target_pose, duration))
                elif cmd == Command.SCHEDULE_WAYPOINTS.value:
                    obs_time = float(command['obs_timestamp'])
                    target_pose = command['target_pose']
                    target_time = float(command['target_time'])
                    
                    target_width = command['target_width']
                    gripper_target_time = float(command['gripper_target_time'])
                    # translate global time to monotonic time
                    target_time = time.monotonic() - time.time() + target_time
                    gripper_target_time = time.monotonic() - time.time() + gripper_target_time
                    curr_time = t_now + dt
                    
                    # print('target time',target_time)
                    # print('curr_time',curr_time)
                    # print(target_pose)
                    # print(target_width)
                    # print('*****************************************************')
                    # print(last_waypoint_time)
                    # print('________________________________lastWaypointTime___________________________-')
                    pose_interp = pose_interp.schedule_waypoint(
                        pose=target_pose,
                        time=target_time,
                        max_pos_speed=self.max_pos_speed,
                        max_rot_speed=self.max_rot_speed,
                        curr_time=curr_time,
                        last_waypoint_time=last_waypoint_time
                    )

                    pose_interp_gripper = pose_interp_gripper.schedule_waypoint(
                                pose=[target_width, 0, 0, 0, 0, 0],
                                time=gripper_target_time,
                                max_pos_speed=self.move_max_speed,
                                max_rot_speed=self.move_max_speed,
                                curr_time=curr_time,
                                last_waypoint_time=last_waypoint_time
                            )

                    last_waypoint_time = target_time

                else:
                    keep_running = False
                    break

            # regulate frequency
            # rtde_c.waitPeriod(t_start)
            t_wait_util = t_start + (iter_idx + 1) * dt
            # print(time.monotonic())
            # print('t_wait_util',t_wait_util)
            # print('------------------------------------------------------------')
            precise_wait(t_wait_util, time_func=time.monotonic)

            # first loop successful, ready to receive command
            if iter_idx == 0:
                self.ready_event.set()
            iter_idx += 1

            if self.verbose:
                print(f"[RTDEPositionalController] Actual frequency {1/(time.monotonic() - t_now)}")

        # finally:
            # manditory cleanup
            # decelerate
        self.robot.robot.motion_enable(enable=False)
        self.robot.robot.disconnect()
        self.ready_event.set()

        if self.verbose:
            print(f"[RTDEPositionalController] Disconnected from robot: {robot_ip}")
