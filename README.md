# ADAS Miniature – Embedded Automotive Supervision System

## Overview

This project designs and implements a miniature automotive supervision system that integrates embedded systems, CAN bus communication, artificial intelligence, and IoT technologies.

The system is built around three STM32F407 microcontrollers communicating through a CAN network. A Jetson Nano processes camera images to recognize road signs and sends the recognition results to the central STM32 controller. Based on the detected signs, the central controller determines the appropriate speed command and communicates it to the motor-control node.

An ESP32 provides wireless connectivity for real-time data transmission to an MQTT broker and visualization through a Node-RED dashboard.

The project also investigates low-power operation and coordinated communication between distributed embedded nodes.

## System Architecture

The system consists of five main components:

- **Node 1 – Motor Control (STM32F407):** Controls the miniature motor using PWM, acquires analog inputs, and measures motor rotational speed using a Timer Input Capture.
- **Node 2 – Environmental Monitoring (STM32F407):** Acquires temperature measurements through a DS1621 sensor and manages time-related information using the RTC.
- **Central Node (STM32F407):** Coordinates CAN communication, collects data from the distributed nodes, processes commands received from the Jetson Nano, and manages the system's operating modes.
- **Jetson Nano – AI Processing:** Captures camera images, performs image processing, recognizes road signs, and transmits classification results to the central controller through UART.
- **ESP32 – IoT Gateway:** Transmits collected measurements and system information through Wi-Fi and MQTT for remote monitoring.

## Main Features

### 1. Distributed Embedded Architecture
- Three STM32F407 microcontrollers.
- CAN bus communication between embedded nodes.
- Distributed acquisition and control.
- UART communication between Jetson Nano and the central STM32.
- PWM motor control and rotational speed measurement.

### 2. AI-Based Road Sign Recognition
- Camera-based image acquisition.
- Image preprocessing using OpenCV.
- Road sign classification using an AI model.
- Recognition of speed-limit signs and STOP signs as mandatory features.
- Additional road sign categories as optional extensions.
- Transmission of recognition results and confidence scores to the central controller.

### 3. Automatic Motor Speed Adaptation
- Speed adjustment according to recognized road signs.
- Conversion of recognized speed limits into calibrated motor RPM setpoints.
- Controlled deceleration and stopping for STOP signs.
- Motor commands transmitted through the central STM32 and CAN network.

### 4. IoT Monitoring
- ESP32-based Wi-Fi connectivity.
- MQTT communication.
- Real-time dashboard using Node-RED.
- Monitoring of temperature, motor speed, operating states, and recognized road signs.

### 5. Low-Power Management
- Sleep mode management for distributed STM32 nodes.
- Standby mode for the central controller.
- RTC-based periodic wake-up.
- Wake-up coordination between the Jetson Nano and central STM32.

## Hardware Components

| Component | Role |
|---|---|
| 3 × STM32F407 | Distributed embedded controllers |
| Jetson Nano | AI inference and image processing |
| Camera | Road sign image acquisition |
| ESP32 | Wireless IoT gateway |
| DS1621 | Temperature measurement |
| Motor + driver | Miniature motor control |
| Optical IR sensor | Rotational speed measurement |
| Potentiometers | Analog input simulation |
| CAN transceivers | Physical CAN bus interface |

*Hardware models and specifications will be finalized during implementation.*

## Software and Technologies

- **Embedded C:** STM32 firmware development.
- **STM32CubeIDE / Keil:** Microcontroller development and debugging.
- **CAN / UART / I2C:** Embedded communication protocols.
- **PWM / Timer Input Capture / ADC:** Motor control and data acquisition.
- **Python:** AI processing and integration.
- **OpenCV:** Image processing.
- **AI / Deep Learning:** Road sign classification.
- **MQTT:** IoT communication.
- **Node-RED:** Real-time monitoring dashboard.
- **Git / GitHub:** Version control and project management.

## Repository Structure

```text
ADAS-Miniature-Embedded-System/
│
├── STM32/
│   ├── Node1_Motor_Control/
│   ├── Node2_Environmental_Monitoring/
│   └── Central_Controller/
│
├── JetsonNano/
│   ├── camera/
│   ├── image_processing/
│   ├── road_sign_recognition/
│   └── uart_communication/
│
├── ESP32/
│   └── MQTT_Gateway/
│
├── NodeRED/
│   └── dashboard/
│
├── Hardware/
│   ├── schematics/
│   └── architecture/
│
├── Documentation/
│   ├── specifications/
│   └── test_reports/
│
└── README.md
```

## Operating Principle

1. The central STM32 periodically requests measurements from Node 1 and Node 2 through the CAN network.
2. The distributed nodes acquire and transmit their measurements.
3. The central controller collects the data and forwards monitoring information to the ESP32.
4. The Jetson Nano processes camera images and recognizes road signs.
5. When a road sign is recognized, the Jetson Nano wakes up the central controller if necessary and sends the recognition result through UART.
6. The central STM32 validates the received information and determines the corresponding motor command.
7. The central controller transmits the speed setpoint to Node 1 through CAN.
8. Node 1 adjusts the motor PWM and measures its rotational speed.
9. The ESP32 publishes system data through MQTT for visualization in Node-RED.

## Project Status

**Development in progress.**

The project is being developed incrementally, including:
- CAN network implementation and validation.
- Distributed STM32 firmware development.
- Motor control and speed measurement.
- Jetson Nano camera integration and road sign recognition.
- UART and CAN communication between processing and control units.
- MQTT-based supervision and dashboard development.
- Low-power operation and wake-up mechanisms.
- System integration and testing.

## Disclaimer

This project is an educational miniature demonstrator. It is not intended for installation in a real vehicle or use as a certified automotive safety system.
