# yolo_to_world/yolo_to_world_node.py
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PointStamped
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

import cv2
import numpy as np
from ultralytics import YOLO
import time
import os

class YoloToWorldNode(Node):
    def __init__(self):
        super().__init__('yolo_to_world')

        # ---- Parameters ----
        self.declare_parameter('device_index', 4)                 # /dev/video4 → 4
        self.declare_parameter('width', 640)
        self.declare_parameter('height', 480)
        self.declare_parameter('fps', 15)

        self.declare_parameter('yolo_model', 'best.pt')           # 学習済み
        self.declare_parameter('conf_thres', 0.5)
        self.declare_parameter('imgsz', 640)

        self.declare_parameter('calib_file', 'calib_cam.npz')     # K, dist を保存したnpz
        self.declare_parameter('camera_height_m', 1.20)
        self.declare_parameter('plane_height_m', 0.75)

        # 世界→カメラの回転（yaw/pitch/roll）
        self.declare_parameter('yaw_deg', 0.0)
        self.declare_parameter('pitch_deg', 0.0)
        self.declare_parameter('roll_deg', 0.0)

        # world座標に出したいときの「カメラ原点 in world」（任意）
        # 例: カメラを world 座標で (Wx, Wy, Wz) に固定している場合
        # アームにつける場合編集
        self.declare_parameter('camera_world_tx', 0.0)
        self.declare_parameter('camera_world_ty', 0.0)
        self.declare_parameter('camera_world_tz', 1.20)  # 地面からの高さなど

        # ---- Load params ----
        p = self.get_parameter
        self.dev = p('device_index').get_parameter_value().integer_value
        W = p('width').get_parameter_value().integer_value
        H = p('height').get_parameter_value().integer_value
        FPS = p('fps').get_parameter_value().integer_value

        self.model_path = p('yolo_model').get_parameter_value().string_value
        self.conf = p('conf_thres').get_parameter_value().double_value
        self.imgsz = p('imgsz').get_parameter_value().integer_value

        self.calib_file = p('calib_file').get_parameter_value().string_value
        cam_h = p('camera_height_m').get_parameter_value().double_value
        pln_h = p('plane_height_m').get_parameter_value().double_value
        self.delta_h = cam_h - pln_h

        yaw = np.deg2rad(p('yaw_deg').get_parameter_value().double_value)
        pitch = np.deg2rad(p('pitch_deg').get_parameter_value().double_value)
        roll = np.deg2rad(p('roll_deg').get_parameter_value().double_value)
        self.R_wc = self.R_wc_from_ypr(yaw, pitch, roll)

        self.t_wc_world = np.array([  # worldに出したい場合のカメラ原点
            p('camera_world_tx').get_parameter_value().double_value,
            p('camera_world_ty').get_parameter_value().double_value,
            p('camera_world_tz').get_parameter_value().double_value
        ], dtype=float)

        # ---- Load intrinsics ----
        self.K, self.dist = self.load_intrinsics(self.calib_file)

        # ---- Camera ----
        self.cap = cv2.VideoCapture(self.dev, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
        self.cap.set(cv2.CAP_PROP_FPS,          FPS)
        if not self.cap.isOpened():
            raise RuntimeError('Camera open failed')

        # ---- YOLO ----
        self.model = YOLO(self.model_path)

        # ---- Publishers ----
        self.pub_cam = self.create_publisher(PointStamped, 'target_point_cam', 10)
        self.pub_world = self.create_publisher(PointStamped, 'target_point_world', 10)
        self.pub_image = self.create_publisher(Image, 'debug_image', 10)
        self.bridge = CvBridge()

        # ---- Timer ----
        self.timer = self.create_timer(0.0, self.loop)  # as fast as possible

        self.get_logger().info('yolo_to_world node started.')

    def load_intrinsics(self, path):
        """
        npz から K と dist を読む。なければ例外を投げる。 
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f'{path} not found.')
        data = np.load(path)
        K = data['K'].astype(float)
        dist = data['dist'].astype(float)
        return K, dist

    def R_wc_from_ypr(self, yaw, pitch, roll=0.0):
        """
        世界座標: zが上（重力と逆向きが+）、xが前、yが左とする（右手系）
        
        Parameters:
            yaw: 世界z軸回り（左を+）。左右の"首振り"
            pitch: 世界x軸回り（下向きを+）。上下の"うなずき"
            roll: 世界z軸回り（時計回りを+）。"ひねり" ※必要なければ0
            
        「世界→カメラ」の回転R_wcを以下で近似する:
            R_wc = R_x(pitch) @ R_z(yaw) @ R_z(roll)
        
        ※IMU等でR_wcが直接得られるならそれを使うのが確実
        """
        cz, sz = np.cos(yaw), np.sin(yaw)
        cx, sx = np.cos(pitch), np.sin(pitch)
        cr, sr = np.cos(roll), np.sin(roll)
        Rz_yaw = np.array([[cz, -sz, 0],[sz, cz, 0],[0,0,1]])
        Rx_pitch = np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]])
        Rz_roll = np.array([[cr,-sr,0],[sr,cr,0],[0,0,1]])
        return Rx_pitch @ Rz_yaw @ Rz_roll  # world->camera

    def intersect_pixel_with_horizontal_plane(self, u, v, K, R_wc, delta_h):
        """
        画素(u, v)がオブジェクトのある水平面と交差する点を計算
        
        Parameters:
            u, v: 画素座標（列、行）
            K: 3x3 カメラ内部パラメータ行列
            R_wc: 3x3 回転（世界→カメラ）
            delta_h: カメラ高 - 目標点高 (m)
        
        Returns: 
            カメラ座標系での3D点 np.array([x,y,z]) (m)
        """
        K_inv = np.linalg.inv(K)
        p = np.array([u, v, 1.0], dtype=float)
        d = K_inv @ p
        d = d / np.linalg.norm(d)

        z_w = np.array([0.0,0.0,1.0])       # world up
        n = R_wc @ z_w                      # plane normal in camera frame
        denom = float(n @ d)
        if abs(denom) < 1e-9:
            return None
        t = -delta_h / denom
        if t <= 0:
            return None
        X_cam = t * d
        return X_cam  # [x,y,z] in camera frame (meters)

    # ====== Main loop ======
    def loop(self):
        ok, frame = self.cap.read()
        if not ok:
            return

        results = self.model(frame, imgsz=self.imgsz, conf=self.conf, verbose=False)[0]

        # 検出のうち「一番自信の高いもの」を1つ選んで配信（必要なら複数に拡張）
        best = None
        best_conf = -1.0
        for b in results.boxes:
            conf = float(b.conf[0].item()) if b.conf is not None else 0.0
            if conf > best_conf:
                best = b
                best_conf = conf

        if best is not None:
            x1, y1, x2, y2 = best.xyxy[0].cpu().numpy().tolist()
            cx, cy = (x1 + x2)/2.0, (y1 + y2)/2.0

            X_cam = self.intersect_pixel_with_horizontal_plane(
                cx, cy, self.K, self.R_wc, self.delta_h
            )

            if X_cam is not None:
                # --- publish (camera frame) ---
                msg_cam = PointStamped()
                msg_cam.header.stamp = self.get_clock().now().to_msg()
                msg_cam.header.frame_id = 'camera' 
                msg_cam.point.x = float(X_cam[0])
                msg_cam.point.y = float(X_cam[1])
                msg_cam.point.z = float(X_cam[2])
                self.pub_cam.publish(msg_cam)

                # --- world frame へ変換（任意）---
                # R_wc: world->camera なので、camera->world は R_cw = R_wc^T
                R_cw = self.R_wc.T
                X_world = R_cw @ X_cam + self.t_wc_world

                msg_w = PointStamped()
                msg_w.header.stamp = msg_cam.header.stamp
                msg_w.header.frame_id = 'world'
                msg_w.point.x = float(X_world[0])
                msg_w.point.y = float(X_world[1])
                msg_w.point.z = float(X_world[2])
                self.pub_world.publish(msg_w)

                # 画面にも描画して debug_image で流す
                cv2.rectangle(frame, (int(x1),int(y1)), (int(x2),int(y2)), (0,255,0), 2)
                cv2.circle(frame, (int(cx),int(cy)), 4, (0,0,255), -1)
                cv2.putText(frame, f"cam: [{X_cam[0]:.2f},{X_cam[1]:.2f},{X_cam[2]:.2f}] m",
                            (int(x1), int(y2)+18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 2)
                cv2.putText(frame, f"world: [{X_world[0]:.2f},{X_world[1]:.2f},{X_world[2]:.2f}] m",
                            (int(x1), int(y2)+36), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 2)

        # debug image
        if self.pub_image.get_subscription_count() > 0:
            img_msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
            img_msg.header.stamp = self.get_clock().now().to_msg()
            img_msg.header.frame_id = 'camera'
            self.pub_image.publish(img_msg)

def main():
    rclpy.init()
    node = YoloToWorldNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.cap.release()
    cv2.destroyAllWindows()
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
