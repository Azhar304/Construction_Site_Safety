import cv2


class VideoProcessor:

    def __init__(self, video_path):
        self.video_path = video_path

    def open(self):

        cap = cv2.VideoCapture(self.video_path)

        if not cap.isOpened():
            raise Exception(
                f"Could not open video: {self.video_path}"
            )

        return cap

    @staticmethod
    def get_video_info(cap):

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))

        return width, height, fps
