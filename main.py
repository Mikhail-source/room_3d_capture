import cv2
import numpy as np
import open3d as o3d
import json
import time
import threading
import math
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn
import os

# Настройки окружения
os.environ["QT_QPA_PLATFORM"] = "xcb"
os.environ["OPENCV_VIDEOIO_PRIORITY_LIST"] = "FFMPEG"

stop_flag = threading.Event()

class Reconstructor:
    def __init__(self):
        # Параметры, которые можно менять горячими клавишами
        self.canny_low = 200
        self.canny_high = 300
        self.depth_scale = 0.005  # Влияет на "объем"
        self.rotation_speed = 0.002 # Скорость поворота облака
        
        self.points = np.empty((0, 3), dtype=np.float32)
        self.colors = np.empty((0, 3), dtype=np.float32)
        self.lock = threading.Lock()
        self.frame_count = 0
        self.angle = 0.0

    def add_frame(self, img_bgr):
        if img_bgr is None or img_bgr.size == 0: return False
        try:
            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (5, 5), 0) # Сглаживание шума
            
            # Детекция граней
            edges = cv2.Canny(gray, self.canny_low, self.canny_high)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            new_pts_list, new_cols_list = [], []
            
            for cnt in contours:
                if cv2.contourArea(cnt) < 20: continue
                
                M = cv2.moments(cnt)
                if M["m00"] == 0: continue
                cx, cy = int(M["m10"]/M["m00"]), int(M["m01"]/M["m00"])
                
                # Эвристическая глубина: центр ближе, края дальше
                dist_x = abs(cx - 320)
                depth = 1.0 + dist_x * self.depth_scale
                depth = np.clip(depth, 0.5, 3.0)
                
                pts = cnt[::3].reshape(-1, 2) # Прореживание точек контура
                if len(pts) == 0: continue
                u, v = pts[:, 0], pts[:, 1]
                
                # Проекция в 3D
                X = (u - 320) * depth / 600.0
                Y = -(v - 240) * depth / 600.0 # Инверсия Y для правильного 3D
                Z = np.full(len(X), depth, dtype=np.float32)
                
                # Проверка на NaN
                mask = np.isfinite(X) & np.isfinite(Y) & np.isfinite(Z)
                if not np.any(mask): continue
                X, Y, Z = X[mask], Y[mask], Z[mask]
                
                # Цвет (зависит от глубины)
                cv_val = np.clip((Z - 0.5) / 2.5, 0, 1)
                cols = np.column_stack([cv_val*0.2, 0.4+cv_val*0.4, np.ones_like(cv_val)])
                
                # Вращение облака вокруг оси Y (имитация облета)
                c, s = math.cos(self.angle), math.sin(self.angle)
                XR = X*c + Z*s
                ZR = -X*s + Z*c
                
                new_pts_list.append(np.column_stack([XR, Y, ZR]))
                new_cols_list.append(cols)
            
            if new_pts_list:
                with self.lock:
                    self.points = np.vstack([self.points, np.vstack(new_pts_list)])
                    self.colors = np.vstack([self.colors, np.vstack(new_cols_list)])
                    self.frame_count += 1
                    self.angle += self.rotation_speed
                    
                    # Ограничение памяти
                    if len(self.points) > 50000:
                        self.points = self.points[-50000:]
                        self.colors = self.colors[-50000:]
                return True
            return False
        except Exception as e:
            print(f"❌ add_frame error: {e}")
            return False

    def get_data(self):
        with self.lock:
            if len(self.points) == 0: return None
            
            # Отправляем только последние 5000 точек для производительности
            count = len(self.points)
            if count > 5000:
                pts = self.points[-5000:]
                cols = self.colors[-5000:]
            else:
                pts = self.points
                cols = self.colors
            
            return {
                "points": pts.tolist(),
                "colors": cols.tolist(),
                "count": len(pts),
                "frames": self.frame_count
            }

class Handler(BaseHTTPRequestHandler):
    recon = None
    def log_message(self, *a): pass
    
    def do_GET(self):
        if self.path == "/events":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            
            last_frame = -1
            while not stop_flag.is_set():
                try:
                    data = self.recon.get_data()
                    # Отправляем только если появились новые данные
                    if data and data["frames"] != last_frame:
                        msg = f"data: {json.dumps(data)}\n\n"
                        self.wfile.write(msg.encode())
                        self.wfile.flush()
                        last_frame = data["frames"]
                    time.sleep(0.1)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    break
        elif self.path == "/":
            path = Path(__file__).parent / "viewer.html"
            if path.exists():
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(path.read_bytes())
        else:
            self.send_response(404)
            self.end_headers()

class Server(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    def handle_error(self, req, addr): pass

def run_server(recon, port=8080):
    Handler.recon = recon
    srv = Server(("127.0.0.1", port), Handler)
    print(f"🌐 SSE Server: http://127.0.0.1:{port}/")
    try:
        srv.serve_forever(poll_interval=0.5)
    finally:
        srv.server_close()

def main():
    print("🎥 Запуск сканера. Вращайте объект. 'Q' — выход.")
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Камера не найдена")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    recon = Reconstructor()
    
    # Запуск сервера в фоновом потоке
    threading.Thread(target=run_server, args=(recon,), daemon=True).start()
    time.sleep(1)
    
    try:
        while not stop_flag.is_set():
            ret, frame = cap.read()
            if not ret or frame is None: break
            
            # Обработка и добавление в облако
            recon.add_frame(frame)
            
            # --- Визуализация в окне камеры ---
            gray_viz = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            edges_viz = cv2.Canny(gray_viz, recon.canny_low, recon.canny_high)
            contours_viz, _ = cv2.findContours(edges_viz, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(frame, contours_viz, -1, (0, 255, 0), 1)
            
            # Интерфейс
            cv2.putText(frame, f"Points: {len(recon.points)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(frame, f"Canny: {recon.canny_low}/{recon.canny_high}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.putText(frame, "1/2: Thresholds  5/6: Depth  Q: Quit", (10, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow("Live Scan", frame)
            
            # Горячие клавиши
            key = cv2.waitKey(10) & 0xFF
            if key == ord('1'): recon.canny_low = max(10, recon.canny_low - 10)
            elif key == ord('2'): recon.canny_low = min(300, recon.canny_low + 10)
            elif key == ord('5'): recon.depth_scale = max(0.001, recon.depth_scale - 0.001)
            elif key == ord('6'): recon.depth_scale = min(0.020, recon.depth_scale + 0.001)
            elif key in [ord('q'), 27]: break
            
    except KeyboardInterrupt:
        pass
    finally:
        stop_flag.set()
        cap.release()
        cv2.destroyAllWindows()
        print(" Завершено.")
        
        # Экспорт модели
        if len(recon.points) > 100:
            print(" Сохранение model.glb...")
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(recon.points)
            pcd.colors = o3d.utility.Vector3dVector(recon.colors)
            # Простая сфера для визуализации (Poisson требует нормалей, здесь используем voxel)
            pcd = pcd.voxel_down_sample(voxel_size=0.02)
            o3d.io.write_point_cloud("model.ply", pcd)
            print("✅ Сохранено в model.ply")

if __name__ == "__main__":
    main()