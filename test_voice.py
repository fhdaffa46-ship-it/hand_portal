from robot_voice import RobotVoice
import time

robot = RobotVoice()

robot.speak("Hello. Hand portal system activated.")
time.sleep(5)

robot.close()