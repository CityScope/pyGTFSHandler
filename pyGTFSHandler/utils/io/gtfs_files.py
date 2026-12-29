"""GTFS file names, columns and unzipping."""
import os
import shutil
import zipfile





ID_COLS = ["trip_id", "service_id", "route_id", "stop_id", "shape_id", "parent_station", "agency_id"]
MANDATORY_COLS = ["trip_id", "service_id", "stop_id"]

MANDATORY_FILES = ["stops.txt","trips.txt","stop_times.txt",["calendar.txt","calendar_dates.txt"]]

PREFERENTIAL_FILES = ["routes.txt","frequencies.txt","calendar.txt","calendar_dates.txt"]

IMPLEMENTED_PARSERS = ["stops.txt","trips.txt","stop_times.txt","calendar.txt","calendar_dates.txt","agency.txt","routes.txt","frequencies.txt","shapes.txt"]

FILE_PAIRS = [
    {'files':["stops.txt","stop_times.txt"],'ids':["stop_id"]},
    {'files':["trips.txt","stop_times.txt", "frequencies.txt"],'ids':["trip_id"]},
    {'files':["calendar.txt","trips.txt","calendar_dates.txt"],'ids':["service_id"]},
    {'files':["trips.txt","routes.txt"],'ids':["route_id"]},
    {'files':["agency.txt","routes.txt"],'ids':["agency_id"]},
    {'files':["trips.txt","shapes.txt"],'ids':["shape_id"]},
]



def search_file(path: str | os.PathLike, file: str) -> str | None:
    """
    Recursively searches for the first file that matches the given filename
    in the directory and its subdirectories.

    Args:
        path (str): The root directory to start searching from.
        file (str): The filename to search for (case-sensitive).

    Returns:
        str | None: The full path of the first matching file, or None if not found.
    """
    for root, dirs, files in os.walk(path):
        for f in files:
            if os.path.splitext(file)[0] == os.path.splitext(f)[0]:
                return os.path.join(root, f)
            
    return None



def unzip(file: str | os.PathLike,output_path: str | os.PathLike | None = None, delete:bool=False, overwrite:bool=True) -> str:
    """Extract a zip next to itself (or into ``output_path``).

    Args:
        file: The zip file.
        output_path: Folder that receives the extracted folder.
        delete: Delete the zip afterwards.
        overwrite: Replace an existing extracted folder.

    Returns:
        The extracted folder.
    """
    if os.path.isfile(file):
        # Extract the ZIP
        extraction_folder, ext = os.path.splitext(file)
        if output_path is not None:
            basename = os.path.basename(extraction_folder)
            extraction_folder = os.path.join(output_path,basename)

        if os.path.exists(extraction_folder):
            if overwrite:
                shutil.rmtree(extraction_folder)
            else:
                return extraction_folder
            
        os.makedirs(extraction_folder, exist_ok=True)
        with zipfile.ZipFile(file, 'r') as zip_ref:
            zip_ref.extractall(extraction_folder)

        if delete:
            shutil.rmtree(file)

        return extraction_folder
    else:
        raise Exception(f"Invalid zip file {file}")
