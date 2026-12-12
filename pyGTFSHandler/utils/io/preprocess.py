"""Preprocessing a GTFS feed on disk."""
import os
import shutil
import copy
import polars as pl

from .csv_reading import (
    validate_and_load_csv,
)
from .gtfs_files import (
    FILE_PAIRS,
    IMPLEMENTED_PARSERS,
    MANDATORY_FILES,
    PREFERENTIAL_FILES,
    search_file,
    unzip,
)


    
    

def preprocess_gtfs(path,output_folder, mandatory_files = MANDATORY_FILES, file_preferences = PREFERENTIAL_FILES, file_pairs = FILE_PAIRS):
    """Check and repair a GTFS feed (zip or folder) into ``output_folder``: mandatory files, preferred alternatives, and
    line-level fixes.

    Args:
        path: Feed zip or folder.
        output_folder: Folder for the cleaned feed.
        mandatory_files: Files (or groups of alternatives) that must exist.
        file_preferences: Preferred file among alternatives.
        file_pairs: Files that only make sense together.

    Returns:
        Path of the cleaned feed folder.

    Raises:
        Exception: If the path does not exist or a mandatory file is missing.
    """
    log = ""
    delete_path = None
    if os.path.isfile(path):
        orig_path = copy.copy(path)
        path = unzip(path)
        log += f"Extracted file {orig_path} to {path} \n"
        delete_path = path
    elif not os.path.isdir(path):
        raise Exception(f"Path {path} does not exist")
    
    mandatory_file_list = []
    mandatory_file_groups = {}
    for file in mandatory_files:
        if isinstance(file,list):
            file_group = []
            for f in file:
                if search_file(path,f) is not None:
                    mandatory_file_list.append(f) 
                    file_group.append(f)

            if len(file_group) > 1:
                for f in file_group:
                    mandatory_file_groups[f] = file_group

            elif len(file_group) == 0:
                print(log)
                raise Exception(f"None of the files {file} not found in folder path {path}. At least one file should exist. This GTFS might be broken.")
        else:
            if search_file(path,file) is None:
                print(log)
                raise Exception(f"File {file} not found in folder path {path}. This GTFS might be broken.")
            else:
                mandatory_file_list.append(file)
    
    gtfs = {}
    gtfs_errors = {}
    for root, dirs, files in os.walk(path):
        for file_name in files:
            file_name, ext = os.path.splitext(file_name)
            if ext == ".txt" or ext == ".csv":  
                file_path = os.path.join(root, file_name + ext)
            else:
                log += f"Can't read file {os.path.join(root, file_name)}. Not a text file. \n"
                continue

            if (file_name + ".txt") not in IMPLEMENTED_PARSERS:
                basename = os.path.basename(path)
                # Ensure the output folder exists
                os.makedirs(os.path.join(output_folder, basename), exist_ok=True)
                shutil.copy2(file_path, os.path.join(output_folder,basename,file_name + '.txt'))
                log += f"File {file_name + ext} has no parser. Copying directly to the output folder. \n"
                continue
            
            try:
                content, errors = validate_and_load_csv(file_path,header=True)
            except Exception as e:
                log += f"Error reading file {file_path}. {e}. \n"
                if (file_name + ".txt") in mandatory_file_list:
                    print(log)
                    raise Exception(f"Error reading file {os.path.join(path,file_path)}. {e}. \n")
                
                continue

            if (len(content) == 0) and (file_name + ".txt" in mandatory_file_list):
                excluded_df = errors.filter(pl.col('excluded'))
                if len(excluded_df) > 0:
                    basename = os.path.basename(path)
                    # Ensure the output folder exists
                    os.makedirs(os.path.join(output_folder, basename), exist_ok=True)
                    error_path = os.path.join(output_folder, basename, f"{file_name}_errors.txt")
                    excluded_df.write_csv(
                        error_path,
                        separator=",",
                        quote_char='"',
                        decimal_comma=False,   # Use '.' for decimals
                        include_header=True
                    )
                    log += f"Created file {error_path} \n"
                    
                print(log)
                if ((file_name+".txt") in mandatory_file_groups.keys()) and (len(mandatory_file_groups[(file_name+".txt")]) > 1):
                    mandatory_file_groups.pop(file_name+".txt", None)
                    for k in mandatory_file_groups.keys():
                        if (file_name+".txt") in mandatory_file_groups[k]: 
                            mandatory_file_groups[k].remove(file_name+".txt")

                    if (file_name+".txt") in mandatory_file_list:
                        mandatory_file_list.remove(file_name+".txt")

                    continue
                elif (file_name+".txt") in mandatory_file_list:
                    raise Exception(f"File {os.path.join(path,file_path)} is empty")
                else:
                    mandatory_file_groups.pop(file_name+".txt", None)
                    for k in mandatory_file_groups.keys():
                        if (file_name+".txt") in mandatory_file_groups[k]: 
                            mandatory_file_groups[k].remove(file_name+".txt")

                    continue

                # warnings.warn(f"File {os.path.join(path,file_path)} is empty")
                # log += f"File {os.path.join(path,file_path)} is empty. \n"

            gtfs[file_name] = content 
            gtfs_errors[file_name] = errors 

    for file in mandatory_files:
        if isinstance(file,list):
            file_group = []
            for f in file:
                if f in mandatory_file_list:
                    file_group.append(f)

            if len(file_group) == 0:
                print(log)
                raise Exception(f"None of the files {file} not found in folder path {path}. At least one file should exist. This GTFS might be broken.")
        else:
            if file not in mandatory_file_list:
                print(log)
                raise Exception(f"File {file} not found in folder path {path}. This GTFS might be broken.")

    for i in range(len(file_pairs)):
        file_list_i = set(file_pairs[i]['files'])
        file_list_i = file_list_i.intersection(set(f + ".txt" for f in gtfs.keys()))
        id_cols = set(file_pairs[i]['ids'])
        preferential_files_i = (
            set(mandatory_file_list).union(file_preferences)
        ).intersection(file_list_i)
        mandatory_files_i = (
            set(mandatory_file_list)
        ).intersection(file_list_i)
        for id_col in id_cols:
            id_vals = None 
            file_without_col = None

            if len(mandatory_files_i) == 0:
                check_file_list = preferential_files_i 
            else:
                check_file_list = mandatory_files_i

            if len(check_file_list) == 0:
                check_file_list = file_list_i

            for file in (set(check_file_list) - set(mandatory_file_groups.keys())):
                if id_col in gtfs[file.removesuffix(".txt")].columns:
                    if len(file_list_i) > 1:
                        # Get the column values as a set of strings
                        current_id_vals = set(
                            map(
                                str, 
                                gtfs[file.removesuffix(".txt")].select(id_col)[id_col].to_list()
                            )
                        )
                        if id_vals is None:
                            # For the first file, just initialize ids
                            id_vals = current_id_vals
                        else:
                            # Intersect with the existing ids
                            id_vals = id_vals.intersection(current_id_vals)  
                else:
                    file_without_col = file 
                    break 

            if file_without_col is None:
                unique_groups = []
                for f in check_file_list:
                    if f in mandatory_file_groups.keys():
                        unique_groups.append(mandatory_file_groups[f])
                
                unique_groups = {tuple(v) for v in unique_groups}
                for file_group in unique_groups:
                    current_id_vals = None
                    has_col = False
                    for file in file_group: 
                        if id_col in gtfs[file.removesuffix(".txt")].columns:
                            has_col = True
                            if len(file_list_i) > 1:
                                # Get the column values as a set of strings
                                current_id_vals_i = set(
                                    map(
                                        str, 
                                        gtfs[
                                            file.removesuffix(".txt")
                                        ].select(id_col)[id_col].to_list()
                                    )
                                )
                                if current_id_vals is None:
                                    # For the first file, just initialize ids
                                    current_id_vals = current_id_vals_i
                                else:
                                    # Intersect with the existing ids
                                    current_id_vals = current_id_vals.union(current_id_vals_i)  

                        else:
                            file_without_col = file

                    if has_col:
                        file_without_col = None 
                        if id_vals is None:
                            # For the first file, just initialize ids
                            id_vals = current_id_vals
                        elif current_id_vals is not None:
                            # Intersect with the existing ids
                            id_vals = id_vals.intersection(current_id_vals) 
                    else:
                        break

            if file_without_col is None:
                if (id_vals is not None) and (len(file_list_i) > 1):
                    for file in file_list_i:
                        not_in_id = set(gtfs[file.removesuffix(".txt")].select(id_col)[id_col].to_list()) - id_vals
                        if len(not_in_id) > 0:
                            log += f"The id column {id_col} in {os.path.join(path,file)} has some ids not used elsewere. Excluding the following {id_col} values: \n" 
                            log += f"{not_in_id} \n" 
                            # warnings.warn(f"len{not_in_id} {check_id_col} ids in {os.path.join(path,check_id_file)} are not used elsewere and are being excluded.")
                            gtfs[file.removesuffix(".txt")] = gtfs[file.removesuffix(".txt")].filter(
                                pl.col(id_col).is_in(id_vals)
                            )
                            gtfs_errors[file.removesuffix(".txt")] = gtfs_errors[file.removesuffix(".txt")].join(
                                gtfs[file.removesuffix(".txt")],on="line_number",how="left"
                            )

            else:
                if len(mandatory_files_i) >= 2: 
                    raise Exception(f"Mandatory column {id_col} not in file {file_without_col}.")
                else:
                    if len(mandatory_files_i) == 0:
                        delete_files_i = [f for f in file_list_i if f not in preferential_files_i]
                    else:
                        delete_files_i = [f for f in file_list_i if f not in mandatory_files_i]

                    if len(delete_files_i) > 0:
                        log += f"Excluding files {[fi for fi in delete_files_i]} as file {file_without_col} does not contain necesary column {id_col}. \n"
                        for key in delete_files_i:
                            key = str(key).removesuffix(".txt")
                            gtfs.pop(key, None)         # remove key if it exists
                            gtfs_errors.pop(key, None)  # remove key if it exists

    basename = os.path.basename(path)
    # Ensure the output folder exists
    os.makedirs(os.path.join(output_folder, basename), exist_ok=True)


    for file_name, df in gtfs.items():
        base_path = os.path.join(output_folder, basename, f"{file_name}.txt")
        df.write_csv(
            base_path,
            separator=",",         # use comma as field separator
            quote_char='"',        # wrap strings with double quotes
            decimal_comma=False,   # False means use '.' as decimal separator
            include_header=True
        )
        log += f"Created file {base_path} \n"

    for file_name, df in gtfs_errors.items():
        if len(df) > 0:
            excluded_df = df.filter(pl.col('excluded'))
            if len(excluded_df) > 0:
                error_path = os.path.join(output_folder, basename, f"{file_name}_errors.txt")
                excluded_df.write_csv(
                    error_path,
                    separator=",",
                    quote_char='"',
                    decimal_comma=False,   # Use '.' for decimals
                    include_header=True
                )
                log += f"Created file {error_path} \n"

            file_log_path = os.path.join(output_folder, basename, f"{file_name}_logs.txt")
            df.write_csv(
                file_log_path,
                separator=",",
                quote_char='"',
                decimal_comma=False,   # Use '.' for decimals
                include_header=True
            )
            log += f"Created file {file_log_path} \n"

    if delete_path is not None:
        shutil.rmtree(delete_path)
        log += f"Deleted file {delete_path} \n"

    with open(os.path.join(output_folder, basename, "logs.txt"), "w", encoding="utf-8") as f:
        f.write(log)

    return os.path.join(output_folder, basename)
