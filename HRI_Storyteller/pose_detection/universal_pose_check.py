""""
Universal Choregraphe Pose Check Box (Python 2.7)
Drop this single reusable Python Script box right after any pose question in your Choregraphe story:

Box Parameters (Right-click box → Edit Box → Parameters +):

LaptopIP (String): Your laptop's IP address on the network/Ethernet (e.g. 169.254.10.20 or 127.0.0.1 if testing on a virtual robot on the same PC).

TargetPose (String): One of REACH_THE_SKY, LONG_WAVE, LOOK_UP, ROWING, LOOK_AROUND, FLYING_NAO, BOW_SHORT_1, or CLAPPING_PLAIN.

Box Outputs (Outputs +, type Bang):

onSuccess → Wire to your "Good job!" praise speech/animation box, then into the next story beat.

onContinue → Wire directly into the next story beat so the story continues smoothly if the child doesn't perform the pose within the -5s to +5s window.
"""

import socket
import json
from naoqi import ALProxy

class MyClass(GeneratedClass):
    def __init__(self):
        GeneratedClass.__init__(self)

    def onInput_onStart(self):
        laptop_ip = self.getParameter("LaptopIP")
        target_pose = self.getParameter("TargetPose")

        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(6.5)  # Covers the 5.0s lookahead window + network margin

        payload = json.dumps({
            "target_pose": target_pose,
            "lookback_seconds": 5.0,
            "lookahead_seconds": 5.0
        })

        try:
            sock.sendto(payload.encode("utf-8"), (laptop_ip, 5006))
            data, _ = sock.recvfrom(1024)
            response = json.loads(data.decode("utf-8"))

            try:
                mem = ALProxy("ALMemory")
                mem.insertData("Story/EngagementScore", response.get("engagement_score", 0))
                mem.insertData("Story/EngagementRating", response.get("rating", ""))
            except Exception:
                pass

            if response.get("status") == "SUCCESS":
                self.onSuccess()
            else:
                self.onContinue()
        except Exception as e:
            self.logger.warn("Pose check fallback: " + str(e))
            self.onContinue()
        finally:
            sock.close()
