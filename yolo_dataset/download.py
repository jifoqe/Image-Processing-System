from roboflow import Roboflow
rf = Roboflow(api_key="WRoVhF82C5xam9GEYhPM")
project = rf.workspace("s-workspace-83gzg").project("max_good")
version = project.version(2)
dataset = version.download("yolov11")
                