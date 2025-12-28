"""
USB IR Thermal Camera Fire Detection System for Industry
Real-time fire/hotspot detection with alarm system + Internet temperature reference
"""

import cv2
import numpy as np
import time
from datetime import datetime
import json
import requests

# ==================== CONFIGURATION ====================
CONFIG = {
    'camera_index': 2,
    'resolution': (1080, 720),
    
    # Location settings (Rohtak, Haryana)
    'latitude': 28.8955,
    'longitude': 76.6066,
    'location_name': 'Rohtak, Haryana',
    
    # Temperature calibration settings
    'use_auto_calibration': True,
    'use_internet_temp': True,  # Use internet temperature as baseline
    'manual_temp_min': None,  # Will be set from internet
    'manual_temp_max': 300.0,
    'temp_offset': 0.0,
    
    # Fire detection thresholds (relative to ambient)
    'fire_threshold': 80.0,
    'warning_threshold': 60.0,
    'critical_threshold': 150.0,
    
    # Alert settings
    'enable_audio_alarm': True,
    'alarm_cooldown': 3.0,
    'alert_log_file': 'fire_alerts.json',
    
    # Display settings
    'colormap': cv2.COLORMAP_INFERNO,
    'fps_limit': 30,
    'log_enabled': True,
    'log_file': 'thermal_log.json',
    'show_temperature_grid': True,
    'grid_size': 8
}

# ==================== WEATHER API ====================
class WeatherService:
    def __init__(self, latitude, longitude, location_name):
        self.latitude = latitude
        self.longitude = longitude
        self.location_name = location_name
        self.current_temp = None
        self.last_update = None
        self.update_interval = 600  # Update every 10 minutes
        self.api_url = "https://api.open-meteo.com/v1/forecast"
    
    def get_current_temperature(self):
        """Fetch current temperature from Open-Meteo API (Free, No API key needed)"""
        try:
            # Check if we need to update
            current_time = time.time()
            if (self.current_temp is not None and 
                self.last_update is not None and 
                current_time - self.last_update < self.update_interval):
                return self.current_temp
            
            # Make API request
            params = {
                'latitude': self.latitude,
                'longitude': self.longitude,
                'current': 'temperature_2m',
                'timezone': 'Asia/Kolkata'
            }
            
            response = requests.get(self.api_url, params=params, timeout=5)
            
            if response.status_code == 200:
                data = response.json()
                self.current_temp = data['current']['temperature_2m']
                self.last_update = current_time
                print(f"✓ Weather update: {self.location_name} - {self.current_temp}°C")
                return self.current_temp
            else:
                print(f"✗ Weather API error: Status {response.status_code}")
                return None
                
        except Exception as e:
            print(f"✗ Weather fetch failed: {str(e)}")
            return None
    
    def get_temperature_or_default(self, default=25.0):
        """Get temperature with fallback to default"""
        temp = self.get_current_temperature()
        if temp is None:
            if self.current_temp is not None:
                print(f"⚠ Using cached temperature: {self.current_temp}°C")
                return self.current_temp
            else:
                print(f"⚠ Using default temperature: {default}°C")
                return default
        return temp

# ==================== CAMERA DETECTION ====================
def find_thermal_camera():
    """Auto-detect available cameras with timeout protection"""
    print("Scanning for cameras...")
    for idx in range(6):
        try:
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 2000)
            
            if cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None:
                    print(f"✓ Camera {idx}: Found ({frame.shape})")
                    cap.release()
                    return idx
            cap.release()
        except Exception as e:
            continue
    
    print("✗ No cameras detected")
    return None

# ==================== TEMPERATURE PROCESSING ====================
class ThermalProcessor:
    def __init__(self, config, weather_service):
        self.config = config
        self.weather_service = weather_service
        self.temp_buffer = []
        self.max_buffer_size = 30
        
        # Calibration values
        self.pixel_min = None
        self.pixel_max = None
        self.calibration_frames = 0
        self.calibration_complete = False
        
        # Get ambient temperature from internet
        self.ambient_temp = self.weather_service.get_temperature_or_default()
        if self.config['use_internet_temp']:
            self.config['manual_temp_min'] = self.ambient_temp
        else:
            self.config['manual_temp_min'] = 0.0
        
        # Fire detection tracking
        self.hotspot_history = []
        self.fire_detected = False
        self.last_fire_time = None
        self.last_weather_update = time.time()
    
    def update_ambient_temperature(self):
        """Periodically update ambient temperature from internet"""
        current_time = time.time()
        if current_time - self.last_weather_update > 600:  # Every 10 minutes
            new_temp = self.weather_service.get_temperature_or_default()
            if new_temp is not None:
                self.ambient_temp = new_temp
                if self.config['use_internet_temp']:
                    self.config['manual_temp_min'] = self.ambient_temp
            self.last_weather_update = current_time
    
    def calibrate_frame(self, frame):
        """Auto-calibrate pixel range for first 60 frames"""
        if self.calibration_complete:
            return
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
        frame_min = np.min(gray)
        frame_max = np.max(gray)
        
        if self.pixel_min is None:
            self.pixel_min = frame_min
            self.pixel_max = frame_max
        else:
            self.pixel_min = min(self.pixel_min, frame_min)
            self.pixel_max = max(self.pixel_max, frame_max)
        
        self.calibration_frames += 1
        
        if self.calibration_frames >= 60:
            self.calibration_complete = True
            print(f"\n✓ Calibration complete!")
            print(f"  Pixel range: {self.pixel_min} - {self.pixel_max}")
            print(f"  Ambient temp (Internet): {self.ambient_temp}°C")
            print(f"  Temp range: {self.config['manual_temp_min']}°C - {self.config['manual_temp_max']}°C")
            print(f"  Fire threshold: {self.config['fire_threshold']}°C")
            print(f"  Warning threshold: {self.config['warning_threshold']}°C\n")
    
    def pixel_to_temp(self, pixel_value):
        """Convert pixel intensity to temperature"""
        if not self.config['use_auto_calibration']:
            return (pixel_value / 255.0) * self.config['manual_temp_max']
        
        if not self.calibration_complete or self.pixel_min is None:
            return 0.0
        
        if self.pixel_max == self.pixel_min:
            normalized = 0.5
        else:
            normalized = (pixel_value - self.pixel_min) / (self.pixel_max - self.pixel_min)
        
        normalized = np.clip(normalized, 0.0, 1.0)
        
        temp_range = self.config['manual_temp_max'] - self.config['manual_temp_min']
        temp = self.config['manual_temp_min'] + (normalized * temp_range)
        temp += self.config['temp_offset']
        
        return temp
    
    def get_roi_temp(self, frame, roi):
        """Extract temperature from region of interest"""
        x, y, w, h = roi
        roi_data = frame[y:y+h, x:x+w]
        
        if len(roi_data.shape) == 3:
            roi_data = cv2.cvtColor(roi_data, cv2.COLOR_BGR2GRAY)
        
        max_pixel = np.max(roi_data)
        avg_pixel = np.mean(roi_data)
        
        max_temp = self.pixel_to_temp(max_pixel)
        avg_temp = self.pixel_to_temp(avg_pixel)
        
        return max_temp, avg_temp
    
    def detect_hotspots(self, gray_frame):
        """Detect fire hotspots using temperature thresholds"""
        h, w = gray_frame.shape
        hotspots = []
        
        # Convert entire frame to temperature map
        temp_map = np.vectorize(self.pixel_to_temp)(gray_frame)
        
        # Find regions above fire threshold
        fire_mask = (temp_map >= self.config['fire_threshold']).astype(np.uint8) * 255
        warning_mask = ((temp_map >= self.config['warning_threshold']) & 
                       (temp_map < self.config['fire_threshold'])).astype(np.uint8) * 255
        critical_mask = (temp_map >= self.config['critical_threshold']).astype(np.uint8) * 255
        
        # Find contours for fire regions
        contours, _ = cv2.findContours(fire_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 50:
                x, y, w, h = cv2.boundingRect(contour)
                roi_temp, avg_temp = self.get_roi_temp(gray_frame, (x, y, w, h))
                
                severity = "CRITICAL" if roi_temp >= self.config['critical_threshold'] else "FIRE"
                
                hotspots.append({
                    'bbox': (x, y, w, h),
                    'max_temp': roi_temp,
                    'avg_temp': avg_temp,
                    'area': area,
                    'severity': severity,
                    'temp_above_ambient': roi_temp - self.ambient_temp
                })
        
        # Add warning regions
        warning_contours, _ = cv2.findContours(warning_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in warning_contours:
            area = cv2.contourArea(contour)
            if area > 100:
                x, y, w, h = cv2.boundingRect(contour)
                roi_temp, avg_temp = self.get_roi_temp(gray_frame, (x, y, w, h))
                
                hotspots.append({
                    'bbox': (x, y, w, h),
                    'max_temp': roi_temp,
                    'avg_temp': avg_temp,
                    'area': area,
                    'severity': "WARNING",
                    'temp_above_ambient': roi_temp - self.ambient_temp
                })
        
        return hotspots, temp_map
    
    def add_to_buffer(self, temp):
        """Maintain rolling temperature buffer"""
        self.temp_buffer.append(temp)
        if len(self.temp_buffer) > self.max_buffer_size:
            self.temp_buffer.pop(0)
    
    def get_smoothed_temp(self):
        """Get moving average temperature"""
        if len(self.temp_buffer) > 0:
            return np.mean(self.temp_buffer)
        return 0.0
    
    def reset_calibration(self):
        """Reset calibration parameters"""
        self.pixel_min = None
        self.pixel_max = None
        self.calibration_frames = 0
        self.calibration_complete = False
        print("Calibration reset - recalibrating...")

# ==================== ALERT SYSTEM ====================
class AlertSystem:
    def __init__(self, config):
        self.config = config
        self.last_alarm_time = 0
        self.alert_count = 0
        self.active_alerts = []
    
    def trigger_alarm(self, hotspots, ambient_temp):
        """Trigger alarm for fire detection"""
        current_time = time.time()
        
        if current_time - self.last_alarm_time < self.config['alarm_cooldown']:
            return
        
        critical_count = sum(1 for h in hotspots if h['severity'] == "CRITICAL")
        fire_count = sum(1 for h in hotspots if h['severity'] == "FIRE")
        
        if critical_count > 0 or fire_count > 0:
            self.last_alarm_time = current_time
            self.alert_count += 1
            
            # Console alarm
            print("\n" + "="*70)
            print(f"🔥 FIRE ALERT #{self.alert_count} - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"   Ambient temperature: {ambient_temp:.1f}°C (from internet)")
            print(f"   Critical zones: {critical_count}")
            print(f"   Fire zones: {fire_count}")
            for i, hotspot in enumerate(hotspots[:3]):
                if hotspot['severity'] in ["FIRE", "CRITICAL"]:
                    print(f"   Zone {i+1}: {hotspot['max_temp']:.1f}°C "
                          f"(+{hotspot['temp_above_ambient']:.1f}°C above ambient) [{hotspot['severity']}]")
            print("="*70 + "\n")
            
            # Log alert
            self.log_alert(hotspots, ambient_temp)
            
            # Audio alarm
            if self.config['enable_audio_alarm']:
                print('\a')
    
    def log_alert(self, hotspots, ambient_temp):
        """Log fire alert to file"""
        alert_entry = {
            'timestamp': datetime.now().isoformat(),
            'alert_id': self.alert_count,
            'ambient_temp': ambient_temp,
            'hotspots': [
                {
                    'max_temp': h['max_temp'],
                    'avg_temp': h['avg_temp'],
                    'temp_above_ambient': h['temp_above_ambient'],
                    'area': h['area'],
                    'severity': h['severity'],
                    'bbox': h['bbox']
                } for h in hotspots if h['severity'] in ["FIRE", "CRITICAL"]
            ]
        }
        
        with open(self.config['alert_log_file'], 'a') as f:
            f.write(json.dumps(alert_entry) + '\n')

# ==================== VISUALIZATION ====================
class ThermalDisplay:
    def __init__(self, config):
        self.config = config
        self.mouse_x, self.mouse_y = 0, 0
        self.roi_active = False
        self.roi_start = None
        self.roi_end = None
        
        cv2.namedWindow('Fire Detection System', cv2.WINDOW_NORMAL)
        cv2.setMouseCallback('Fire Detection System', self._mouse_callback)
    
    def _mouse_callback(self, event, x, y, flags, param):
        """Handle mouse events for ROI selection"""
        self.mouse_x, self.mouse_y = x, y
        
        if event == cv2.EVENT_LBUTTONDOWN:
            self.roi_start = (x, y)
            self.roi_active = True
        elif event == cv2.EVENT_LBUTTONUP:
            self.roi_end = (x, y)
            self.roi_active = False
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.roi_start = None
            self.roi_end = None
    
    def draw_info_panel(self, frame, fps, max_temp, avg_temp, ambient_temp, calibration_status, alert_count, location):
        """Draw information overlay"""
        h, w = frame.shape[:2]
        overlay = frame.copy()
        
        # Status color based on temperature
        if max_temp >= self.config['critical_threshold']:
            status_color = (0, 0, 255)
            status_text = "CRITICAL FIRE"
        elif max_temp >= self.config['fire_threshold']:
            status_color = (0, 100, 255)
            status_text = "FIRE DETECTED"
        elif max_temp >= self.config['warning_threshold']:
            status_color = (0, 255, 255)
            status_text = "WARNING"
        else:
            status_color = (0, 255, 0)
            status_text = "NORMAL"
        
        # Info panel background
        panel_height = 170
        cv2.rectangle(overlay, (5, 5), (w-5, panel_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Status bar
        cv2.rectangle(frame, (10, 10), (w-10, 40), status_color, -1)
        cv2.putText(frame, status_text, (20, 32), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Text info
        info_texts = [
            f"FPS: {fps:.1f} | Alerts: {alert_count} | Location: {location}",
            f"Ambient (Internet): {ambient_temp:.1f}C | Room Max: {max_temp:.1f}C | Avg: {avg_temp:.1f}C",
            f"Above Ambient: +{max_temp-ambient_temp:.1f}C",
            f"Thresholds: Warn={self.config['warning_threshold']:.0f}C Fire={self.config['fire_threshold']:.0f}C Critical={self.config['critical_threshold']:.0f}C",
            f"Time: {datetime.now().strftime('%H:%M:%S')}"
        ]
        
        if not calibration_status:
            info_texts.insert(0, "⚠ CALIBRATING... Please wait")
        
        for i, text in enumerate(info_texts):
            color = (0, 255, 255) if i == 0 and not calibration_status else (255, 255, 255)
            cv2.putText(frame, text, (10, 60 + i*20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        
        return frame
    
    def draw_hotspots(self, frame, hotspots):
        """Draw bounding boxes around detected hotspots"""
        for hotspot in hotspots:
            x, y, w, h = hotspot['bbox']
            temp = hotspot['max_temp']
            temp_above = hotspot['temp_above_ambient']
            severity = hotspot['severity']
            
            # Color based on severity
            if severity == "CRITICAL":
                color = (0, 0, 255)
                thickness = 4
            elif severity == "FIRE":
                color = (0, 100, 255)
                thickness = 3
            else:
                color = (0, 255, 255)
                thickness = 2
            
            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, thickness)
            
            # Draw label
            label = f"{severity}: {temp:.1f}C (+{temp_above:.1f}C)"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            cv2.rectangle(frame, (x, y-25), (x+label_size[0]+10, y), color, -1)
            cv2.putText(frame, label, (x+5, y-8), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            
            # Draw center crosshair
            cx, cy = x + w//2, y + h//2
            cv2.drawMarker(frame, (cx, cy), color, cv2.MARKER_CROSS, 20, 2)
        
        return frame
    
    def draw_temperature_scale(self, frame, ambient_temp):
        """Draw temperature scale bar"""
        h, w = frame.shape[:2]
        
        bar_width = 30
        bar_height = h - 60
        bar_x = w - 50
        bar_y = 30
        
        gradient = np.linspace(255, 0, bar_height, dtype=np.uint8).reshape(-1, 1)
        gradient = np.repeat(gradient, bar_width, axis=1)
        gradient_color = cv2.applyColorMap(gradient, self.config['colormap'])
        
        frame[bar_y:bar_y+bar_height, bar_x:bar_x+bar_width] = gradient_color
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x+bar_width, bar_y+bar_height), (255, 255, 255), 2)
        
        # Temperature labels
        temp_max = self.config['manual_temp_max']
        temp_min = ambient_temp
        temp_fire = self.config['fire_threshold']
        temp_warn = self.config['warning_threshold']
        
        cv2.putText(frame, f"{temp_max:.0f}C", (bar_x-60, bar_y+10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        # Ambient temperature line
        ambient_y = bar_y + bar_height - 10
        cv2.line(frame, (bar_x-10, ambient_y), (bar_x+bar_width+10, ambient_y), (0, 255, 0), 2)
        cv2.putText(frame, f"{temp_min:.0f}C", (bar_x-60, ambient_y+5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        
        # Fire threshold line
        fire_y = int(bar_y + bar_height * (1 - (temp_fire-temp_min)/(temp_max-temp_min)))
        cv2.line(frame, (bar_x-10, fire_y), (bar_x+bar_width+10, fire_y), (0, 0, 255), 2)
        cv2.putText(frame, f"{temp_fire:.0f}C", (bar_x-60, fire_y+5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        
        # Warning threshold line
        warn_y = int(bar_y + bar_height * (1 - (temp_warn-temp_min)/(temp_max-temp_min)))
        cv2.line(frame, (bar_x-10, warn_y), (bar_x+bar_width+10, warn_y), (0, 255, 255), 2)
        cv2.putText(frame, f"{temp_warn:.0f}C", (bar_x-60, warn_y+5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        
        return frame
    
    def draw_crosshair(self, frame, temp, ambient_temp):
        """Draw crosshair at mouse position"""
        cv2.line(frame, (self.mouse_x-15, self.mouse_y), 
                (self.mouse_x+15, self.mouse_y), (0, 255, 0), 2)
        cv2.line(frame, (self.mouse_x, self.mouse_y-15), 
                (self.mouse_x, self.mouse_y+15), (0, 255, 0), 2)
        
        temp_diff = temp - ambient_temp
        label = f"{temp:.1f}C (+{temp_diff:.1f}C)"
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
        
        cv2.rectangle(frame, (self.mouse_x+20, self.mouse_y-25), 
                     (self.mouse_x+25+label_size[0], self.mouse_y-5), (0, 0, 0), -1)
        cv2.putText(frame, label, (self.mouse_x+25, self.mouse_y-10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        return frame
    
    def draw_roi(self, frame):
        """Draw selected ROI"""
        if self.roi_start and self.roi_end:
            cv2.rectangle(frame, self.roi_start, self.roi_end, (0, 255, 255), 3)
        elif self.roi_start and self.roi_active:
            cv2.rectangle(frame, self.roi_start, (self.mouse_x, self.mouse_y), (255, 255, 0), 2)
        
        return frame
    
    def get_roi(self):
        """Return current ROI coordinates"""
        if self.roi_start and self.roi_end:
            x1, y1 = self.roi_start
            x2, y2 = self.roi_end
            return (min(x1,x2), min(y1,y2), abs(x2-x1), abs(y2-y1))
        return None

# ==================== MAIN APPLICATION ====================
def main():
    # Initialize weather service
    print("Initializing weather service...")
    weather_service = WeatherService(
        CONFIG['latitude'], 
        CONFIG['longitude'],
        CONFIG['location_name']
    )
    
    # Get initial ambient temperature
    ambient_temp = weather_service.get_temperature_or_default()
    print(f"✓ Ambient temperature: {ambient_temp}°C")
    
    # Initialize camera
    if CONFIG['camera_index'] is None:
        CONFIG['camera_index'] = find_thermal_camera()
        if CONFIG['camera_index'] is None:
            print("Error: No camera found. Check connections.")
            return
    
    cam = cv2.VideoCapture(CONFIG['camera_index'], cv2.CAP_DSHOW)
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, CONFIG['resolution'][0])
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, CONFIG['resolution'][1])
    cam.set(cv2.CAP_PROP_FPS, CONFIG['fps_limit'])
    
    if not cam.isOpened():
        print(f"Error: Cannot open camera {CONFIG['camera_index']}")
        return
    
    print("\n" + "="*70)
    print("🔥 INDUSTRIAL FIRE DETECTION SYSTEM WITH INTERNET WEATHER")
    print("="*70)
    print(f"✓ Camera: Index {CONFIG['camera_index']}")
    print(f"✓ Location: {CONFIG['location_name']}")
    print(f"✓ Ambient Temp (Internet): {ambient_temp}°C")
    print(f"✓ Temp Range: {ambient_temp}-{CONFIG['manual_temp_max']}°C")
    print(f"✓ Fire Threshold: {CONFIG['fire_threshold']}°C")
    print(f"✓ Warning Threshold: {CONFIG['warning_threshold']}°C")
    print(f"✓ Critical Threshold: {CONFIG['critical_threshold']}°C")
    print("\nControls:")
    print("  Q - Quit")
    print("  S - Save screenshot")
    print("  C - Toggle colormap")
    print("  R - Reset calibration")
    print("  A - Toggle audio alarm")
    print("  W - Refresh weather data")
    print("  + - Increase fire threshold (+5°C)")
    print("  - - Decrease fire threshold (-5°C)")
    print("  Mouse - Point temperature")
    print("  Left Click+Drag - Monitor specific ROI")
    print("="*70 + "\n")
    
    # Initialize components
    processor = ThermalProcessor(CONFIG, weather_service)
    display = ThermalDisplay(CONFIG)
    alert_system = AlertSystem(CONFIG)
    
    # Performance tracking
    fps_time = time.time()
    fps = 0
    frame_count = 0
    
    # Main loop
    while True:
        ret, frame = cam.read()
        if not ret:
            print("Warning: Frame read failed")
            time.sleep(0.1)
            continue
        
        # Update ambient temperature periodically
        processor.update_ambient_temperature()
        
        # Auto-calibrate if enabled
        if CONFIG['use_auto_calibration'] and not processor.calibration_complete:
            processor.calibrate_frame(frame)
        
        # Convert to grayscale and apply colormap
        if len(frame.shape) == 2:
            gray_frame = frame
            display_frame = cv2.applyColorMap(frame, CONFIG['colormap'])
        else:
            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            display_frame = cv2.applyColorMap(gray_frame, CONFIG['colormap'])
        
        # Calculate FPS
        frame_count += 1
        if frame_count >= 10:
            fps = frame_count / (time.time() - fps_time)
            fps_time = time.time()
            frame_count = 0
        
        # Get mouse position temperature
        if 0 <= display.mouse_y < gray_frame.shape[0] and 0 <= display.mouse_x < gray_frame.shape[1]:
            pixel_val = gray_frame[display.mouse_y, display.mouse_x]
            mouse_temp = processor.pixel_to_temp(pixel_val)
        else:
            mouse_temp = 0.0
        
        # Calculate overall statistics
        max_temp = processor.pixel_to_temp(np.max(gray_frame))
        avg_temp = processor.pixel_to_temp(np.mean(gray_frame))
        
        # Detect hotspots/fire
        hotspots = []
        if processor.calibration_complete:
            hotspots, temp_map = processor.detect_hotspots(gray_frame)
            
            # Trigger alarms if fire detected
            if len(hotspots) > 0:
                alert_system.trigger_alarm(hotspots, processor.ambient_temp)
        
        # ROI temperature tracking
        roi = display.get_roi()
        if roi and roi[2] > 0 and roi[3] > 0:
            roi_max_temp, roi_avg_temp = processor.get_roi_temp(gray_frame, roi)
            processor.add_to_buffer(roi_max_temp)
        
        # Draw visualizations
        display_frame = display.draw_info_panel(display_frame, fps, max_temp, avg_temp, 
                                                processor.ambient_temp, processor.calibration_complete, 
                                                alert_system.alert_count, CONFIG['location_name'])
        display_frame = display.draw_temperature_scale(display_frame, processor.ambient_temp)
        display_frame = display.draw_hotspots(display_frame, hotspots)
        display_frame = display.draw_crosshair(display_frame, mouse_temp, processor.ambient_temp)
        display_frame = display.draw_roi(display_frame)
        
        cv2.imshow('Fire Detection System', display_frame)
        
        # Keyboard controls
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('s'):
            filename = f"fire_detection_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(filename, display_frame)
            print(f"✓ Screenshot saved: {filename}")
        elif key == ord('c'):
            colormaps = [cv2.COLORMAP_INFERNO, cv2.COLORMAP_HOT, cv2.COLORMAP_JET, 
                        cv2.COLORMAP_RAINBOW, cv2.COLORMAP_TURBO]
            current_idx = colormaps.index(CONFIG['colormap'])
            CONFIG['colormap'] = colormaps[(current_idx + 1) % len(colormaps)]
            print(f"Colormap changed")
        elif key == ord('r'):
            processor.reset_calibration()
            CONFIG['temp_offset'] = 0.0
        elif key == ord('a'):
            CONFIG['enable_audio_alarm'] = not CONFIG['enable_audio_alarm']
            print(f"Audio alarm {'enabled' if CONFIG['enable_audio_alarm'] else 'disabled'}")
        elif key == ord('w'):
            print("Refreshing weather data...")
            processor.last_weather_update = 0
            processor.update_ambient_temperature()
        elif key == ord('+') or key == ord('='):
            CONFIG['fire_threshold'] += 5.0
            print(f"Fire threshold: {CONFIG['fire_threshold']:.0f}°C")
        elif key == ord('-') or key == ord('_'):
            CONFIG['fire_threshold'] = max(50.0, CONFIG['fire_threshold'] - 5.0)
            print(f"Fire threshold: {CONFIG['fire_threshold']:.0f}°C")
        
        # Data logging
        if CONFIG['log_enabled'] and frame_count == 0 and processor.calibration_complete:
            log_entry = {
                'timestamp': datetime.now().isoformat(),
                'ambient_temp': float(processor.ambient_temp),
                'max_temp': float(max_temp),
                'avg_temp': float(avg_temp),
                'temp_above_ambient': float(max_temp - processor.ambient_temp),
                'hotspots': len(hotspots),
                'fire_detected': len([h for h in hotspots if h['severity'] in ["FIRE", "CRITICAL"]]) > 0
            }
            with open(CONFIG['log_file'], 'a') as f:
                f.write(json.dumps(log_entry) + '\n')
    
    # Cleanup
    cam.release()
    cv2.destroyAllWindows()
    print("\n✓ Fire Detection System closed")
    print(f"✓ Total alerts: {alert_system.alert_count}")

if __name__ == "__main__":
    main()
