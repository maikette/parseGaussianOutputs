"""
July 3rd, 2023
Maia Ketteridge
Boise State Universtiy, Micron School of Materials Science and Engineering 


This script is intended to take Guassian Output Jobs, extract relevent data, and save as CSV
See README.md for more. 

"""
VERSION = 1.4

import os
import argparse
import glob
import pandas as pd
import re
import cclib
import numpy as np
import math
import datetime

from copy import deepcopy

class MyConstants:
    hartree_to_eV = 27.2114
    hartree_to_kJ = 4.35974*10**(-21)
    au_to_dyebye = 1/0.393456
    nA = 6.02214*10**23
    k_eV = 8.617 * 10 ** -5
    speed_of_light = 299792458

LOG_PRINT_OUTPUT = "parseGaussianOutputs.log"
def log_print(message:str, print_to_consule = True, file_mode = "a+") -> str:
    """ Writes a message to file, and to consule if requested. Returns the message again  (useful for exception)"""

    if print_to_consule:
        print(message)

    with open(LOG_PRINT_OUTPUT, file_mode) as write_file:
        write_file.write(datetime.datetime.now().isoformat())
        write_file.write("  |   " + message + "\n")

    return message

def unit_vector(vector):
    """ Returns the unit vector of the vector.  
    #Credit to https://stackoverflow.com/questions/2827393/angles-between-two-n-dimensional-vectors-in-python"""
    return vector / np.linalg.norm(vector)

def angle_between(v1, v2):
    """ Returns the angle in degrees between vectors 'v1' and 'v2'::
            Credit to https://stackoverflow.com/questions/2827393/angles-between-two-n-dimensional-vectors-in-python
    """
    if any(i == None for i in v1) or any(i == None for i in v2):
        return None
    else:
        v1_u = unit_vector(v1)
        v2_u = unit_vector(v2)
        return np.arccos(np.clip(np.dot(v1_u, v2_u), -1.0, 1.0)) * (180/math.pi)

def angle_between_smaller(v1, v2):
    """ Returns the smallest angle in degrees between vectors 'v1' and 'v2'::
        Determines the angle between two vectors. If the angle is greater than 90, then in will output 180 - angle.
    """
    if any(i == None for i in v1) or any(i == None for i in v2):
        return None
    else:
        a = angle_between(v1,v2)
        if a > 90:
            a = 180 - a
        return a

def create_output_directory(parent_directory: str, output_directory: str, verbose: bool):
    """Create the output directory """

    full_path = os.path.join(parent_directory, output_directory)
    if not os.path.exists(full_path):
        os.makedirs(full_path, exist_ok=True)

def process_arguments() -> tuple:
    ''' Process Arguments from Command Line, and does some clean-up. Returns a tuple in the form 
    (processed_args : argsparse.Namespace, raw_passed_args : argparse.Namespace). processed_args 
     is the full processed arugments, and raw_passed_args is the raw passed args without any
      processing.  '''
    parser = argparse.ArgumentParser(
        prog="Parse Gaussian Ouputs",
        epilog=f"Intended to Parse Gaussian Ouputs.",
        fromfile_prefix_chars='@') # NOTE That this means that putting all the parameters in a file, then passing that with a "@" in front of it, 
                                   # Means it will take parameters from that file. 

    parser.add_argument('-pd', '--parentDirectory', default="", help="Parent Directory for all data files.")
    parser.add_argument('-o', '--outputDirectory', default="outputs", help="Directory to place all output and log files.")
    parser.add_argument('-f', '--fileNames', default="all", help="Comma-seperated list of filename. Same filename = same structure."
                        "\n--Special Options:-- \n'range:<range> : Range of Integers | Example: 'range:5-7,9' would be integers 5,6,7,9."
                        "\n'all' : Get files names from first subgroup. Gathers all files of dataFileType with the correct prefix and/or suffix.")
    parser.add_argument('-dt', '--dataFileType', default="out", help="File extension of all guassian output files.")
    parser.add_argument('-gt', '--groupTypes', nargs="*", default=[],help="List of job types for each group. By default, the job types are infered from the "
                        "job route line. However, you may use this arugment to override those values. Use as '_' an entry to space out values."
                         "Options: TD (excited state, time-dependent), TD-OPT (excited state optimization), OPT (ground-state optimization), "
                         "SP (ground state single point)")
    parser.add_argument('-gp', '--groupPrefixes', nargs="*", default=[],help="List of prefixes for each group. Note that anything with the "
                                                                             "same base file name must be the same structure. These prefixes can be "
                                                                             "file name parts and/or subdirectories.  Use as '_' an entry to space out values.")
    parser.add_argument('-gs', '--groupSuffixes', nargs="*", default=[],help="List of file-name suffixes for each group. Note that anything with the "
                                                                             "same base file name must be the same structure. Use as '_' an entry to space out values.")
    parser.add_argument('-gn', '--groupNotes', nargs='*', default=[], help="Just an extra note to be output with each group. Doesn't effect results. ")
    parser.add_argument('-gsl', '--groupSolvents', nargs="*", default=[], help= "List of solvents for each group. By default, the solvents are infered from the "
                        "job route line. However, you may use this arugment to override those values. Use as '_' an entry to space out values.")
    parser.add_argument('-gsm', '--groupSolventMethods', nargs="*", default=[], help="List of solvent methods for each group. By default, the solvent methods are infered from the "
                        "job route line. However, you may use this arugment to override those values. Use as '_' an entry to space out values.")
    parser.add_argument('-v', "--verbose", action='store_true', help="Determines how much is printed to the consule. Does not effect log file output. ")
    args, unknown = parser.parse_known_args()

    # Catch unknown arugments. 
    unknown = [i for i in unknown if i]
    if len(unknown) != 0:
        raise Exception(log_print("ERROR: Unexpected argument(s): " + " , ".join(unknown)))
    
    raw_passed_args = deepcopy(args)

    #### ---- General Cleanup
    for argname in args.__dict__:
        if type(args.__getattribute__(argname)) is list:
            # Remove any empty entries in lists (helpful to allow spacing line between list attributes)
            print(args.__getattribute__(argname))
            args.__setattr__(argname, 
                             [i for i in args.__getattribute__(argname) if i.strip()])
                        
            #Remove quotation marks around entries. 
            try:
                args.__setattr__(argname, 
                                [i[1:-1] if i[0] == "\"" == i[-1] == "\"" else i for i in args.__getattribute__(argname)])
            except:
                continue
            
            print(args.__getattribute__(argname))

            
        
        elif type(args.__getattribute__(argname)) is str:
            # Remove any leading and trailing spaces from strings
            args.__setattr__(argname,
                             args.__getattribute__(argname).strip())
            
            if args.__getattribute__(argname) != "" and args.__getattribute__(argname)[0] == args.__getattribute__(argname)[-1] == "\"":
                args.__setattr__(argname, args.__getattribute__(argname)[1:-1])
            
    ## --- Specfic Cleanup
    
    args.outputDirectory = args.outputDirectory.replace(
        r"/" if os.sep == "\\" else "/",
        os.sep
    )

    # TODO - FIX THIS NIGHTMARE
    for i in range(0, len(args.groupPrefixes)):
        #For sib group prefixes, make sure any path deliminaters are correct for the os
        # Helps simplify things down the line
        args.groupPrefixes[i] = args.groupPrefixes[i].replace(
            r"/" if os.sep == "\\" else "/",
            os.sep
        )
        
        # If the prefix is "_+", replace with empty string
        # Allows spacing
        if re.fullmatch(r'_+', args.groupPrefixes[i]):
            args.groupPrefixes[i] = ""

    for i in range(0, len(args.groupSuffixes)):            
        # If the suffix is "_+", replace with empty string
        # Allows spacing
        if re.fullmatch(r'_+', args.groupSuffixes[i]):
            args.groupSuffixes[i] = ""

        # If the prefix is "_+", replace with empty string
        # Allows spacing
        if re.fullmatch(r'_+', args.groupSuffixes[i]):
            args.groupSuffixes[i] = ""

    for i in range(0, len(args.groupSolvents)):            
        # If the suffix is "_+", replace with empty string
        # Allows spacing
        if re.fullmatch(r'_+', args.groupSolvents[i]):
            args.groupSolvents[i] = ""

    for i in range(0, len(args.groupSolventMethods)):            
        # If the suffix is "_+", replace with empty string
        # Allows spacing
        if re.fullmatch(r'_+', args.groupSolventMethods[i]):
            args.groupSolventMethods[i] = ""

    for i in range(0, len(args.groupTypes)):            
        # If the suffix is "_+", replace with empty string
        # Allows spacing
        if re.fullmatch(r'_+', args.groupTypes[i]):
            args.groupTypes[i] = ""

    for i in range(0, len(args.groupNotes)):            
        # If the suffix is "_+", replace with empty string
        # Allows spacing
        if re.fullmatch(r'_+', args.groupNotes[i]):
            args.groupNotes[i] = ""

    return args, raw_passed_args

def get_file_names(args: argparse.Namespace) -> list:
    """ Takes the cleaned arguments, and generates a list of filenames, to be used to 
     gather output files.  """

    # Go to the first subgroup, remove prefixes and subfixes from output files, and take file names from there
    if args.fileNames == 'all':
        
        log_print("INFO: 'all' option detected for file names. Taking file names from the first group.", print_to_consule=args.verbose)

        file_start_pattern = ""
        if args.parentDirectory != "":
            file_start_pattern += f"{args.parentDirectory}{os.sep}"
        
        if args.groupPrefixes:
            file_start_pattern += args.groupPrefixes[0]
        
        file_end_pattern = ""
        if args.groupSuffixes:
            file_end_pattern += args.groupSuffixes[0]

        file_end_pattern += f".{args.dataFileType}"
        
        file_names = [i[len(file_start_pattern):-len(file_end_pattern)] for i in glob.glob(f"{file_start_pattern}*{file_end_pattern}")]
    
    elif args.fileNames.startswith("range:"):

        log_print("INFO: 'range' option detected for file names", print_to_consule=args.verbose)

        file_names = []
        for substring in args.fileNames[6:].split(","):
            if substring.isnumeric():
                print(substring)
                file_names += str(substring)
                continue

            # Otherwise, assume it's a "range" with and "-" between two letters. 
            range_split = substring.split("-")
            if len(range_split) != 2 or not all([i.isnumeric() for i in range_split]):
                raise Exception(log_print(f"ERROR: {args.fileNames[6:]} is not a valid range or list of numbers. "))
            
            file_names.extend([str(i) for i in range(int(range_split[0]), int(range_split[1]) + 1)])    

        #Remove Duplicates
        file_names = list(dict.fromkeys(file_names))

    else:
        log_print(f"INFO: Files names listed in comma seperated list.", print_to_consule=args.verbose)

        file_names = args.fileNames.split(",")

    log_print(f"INFO: File names determined: {', '.join(file_names)}", print_to_consule=args.verbose)
        
    return file_names

def __get_general_job_info(file_path) -> list:
    """ Returns some general info about the job (that cclib is not able to extract) 
    Returns a list of string in the following format: 
    [Job Type (SP or FOPT), Exchange Functional and TD info, Basis Set, Date-of-Completion, 
    Route Section, Title, Charge and Mulitplicity, Route Job Type (TD-OPT, TD-SP, OPT, SP), TD-root,
    TD-nstates, Route Job Type, Solvent, Solvent Method]"""

    # Quick and Dirty Way of Doing this
    end_of_job_data = ""
    with open(file_path, 'r') as read_file:
        start_flag = False
        for line in read_file:
            line = line.rstrip("\n")
            line = line.strip()
            if len(line) < 70:
                line = line + " "*(70 - len(line))
            if not start_flag and len(line) == 70 and line.startswith("1\\1\\"):
                start_flag = True
                end_of_job_data += line
            elif start_flag and line.endswith(r"\\@"):
                end_of_job_data += line
                start_flag = False
                break
            elif start_flag:
                end_of_job_data += line
                
    #print(end_of_job_data)
    split_data = end_of_job_data.split("\\")

    if len(split_data) < 16:
        print(split_data)
        log_print(f"WARNING: Can't find general job info for {file_path}")
        return [""] * 12
    
    split_route_line = split_data[11].split()

    # Determine Job type from route line. (Four Options) 
    TD_Flag = False
    if re.search(r"(?<!\S)td[\(=]|(?<!\S)td(?!\S)", split_data[11]):
        TD_Flag = True
    
    OPT_Flag = False
    if re.search(r"(?<!\S)opt[\(=]|(?<!\S)opt(?!\S)", split_data[11]):
        OPT_Flag = True

    if TD_Flag and OPT_Flag:
        route_job_type = "TD-OPT"
    elif TD_Flag and not OPT_Flag:
        route_job_type = "TD"
    elif not TD_Flag and OPT_Flag:
        route_job_type = "OPT"
    else:
        route_job_type = "SP"

    #Processed General Info
    td_root = None
    search = re.search(r"(?<!\S)td=*\(.*root=([0-9])+.*\)(?!\S)", split_data[11], flags=re.IGNORECASE)
    if search:
        td_root = int(search[1])

    td_nstates = None
    search = re.search(r"(?<!\S)td=*\(.*nstates=([0-9]+).*\)(?!\S)", split_data[11], flags=re.IGNORECASE)
    if search:
        td_nstates = int(search[1])

    if route_job_type in ["TD", "TD-OPT"]:
        if td_nstates == "":
            log_print(f"INFO: Detected a {route_job_type} type job for {file_path}, but unable to determine "
                      f"the number of calcauted states (nstates). Detected Route Line: {split_data[11]}. Setting to 3.", args.verbose)
            td_nstates = 3
        if td_root == "":
            log_print(f"INFO: Detected a {route_job_type} type job for {file_path}, but unable to determine "
                      f"the root states. Detected Route Line: {split_data[11]}. Setting to 1.", args.verbose)
            td_nstates = 1


    # Determine Solvent
    solvent = "vacuum"
    solvent_method = ""
    search = re.search(r"(?<!\S)scrf=?((\S*)(?!\S)|\((.*)\))", split_data[11])
    if search:
        methods = {
                "pcm" : "iefpcm",
                "iefpcm" : "iefpcm",
                "cpcm" : "cpcm",
                "ipcm": "ipcm",
                "isodensity": "ipcm",
                "scipcm": "scipcm",
                "smd": "smd",
                "dipole": "dipole"
            }

        method_found_flag = False
        solvent_found_flag= False
        for i in search[1].strip("()").split(","):
            i = i.strip().lower()
            if i in methods: 
                solvent_method = methods[i]
                method_found_flag = True
            elif i.startswith("solvent="):
                solvent = i[8:]
                solvent_found_flag = True

        # DEFAULTS
        if not method_found_flag:
            solvent_method = methods["pcm"]
            log_print(f"INFO: Solvation detected for {file_path}, but no method found. Using default ({solvent_method})", args.verbose)
        
        if not solvent_found_flag:
            solvent = "water"
            log_print(f"INFO: Solvation detected for {file_path}, but no solvent found. Using default ({solvent})", args.verbose)
         

    return split_data[3:6] + split_data[8:9] + split_data[11:12] + split_data[13:14] + split_data[15:16]  \
            + [td_root, td_nstates, route_job_type, solvent, solvent_method]

def _gather_data_one_file(parent_directory: str, file_name: str, type : str, prefix : str, 
                suffix : str, file_extension: str, group_index : int, solvent:str, solvent_method : str,
                note : str, verbose: bool) -> dict:
    ''' Reads a guassian output file, and returns a dictionary with values of interest'''

    all_data = {
        "Group Index": group_index,
        "File Name": file_name,
        "Group Prefix": prefix,
        "Group Suffix": suffix,
        "Job Type": "", # Set further down in function.  
        "Solvent": "", # Set further down in function. 
        "Solvent Method": "",
        "XCF": "",
        "Basis Set": "",
        "Group Note": note,
        "Job Title": "",
        "Date of Completion": "",
        "File Job Type": "",
        "Route Section": "",
        "Route Job Type": "",
        "Route Solvent": "",
        "Route Solvent Method": "",
        "Charge, Mulitplicity": "",
        "TD-root": None, 
        "TD-nstates": None,
        "SCF Energy (eV)": None,
        "Dipole Moment - X (Debye)": None, 
        "Dipole Moment - Y (Debye)": None, 
        "Dipole Moment - Z (Debye)": None, 
        "Dipole Moment - Norm (Debye)": None, 
        "Transition Dipoles - X (Debye)": None, 
        "Transition Dipoles - Y (Debye)": None, 
        "Transition Dipoles - Z (Debye)": None, 
        "Transition Dipoles - Norm (Debye)": None,
        "Transition Oscillator Strenths": None,
        "Excitation Wavelength (nm)": None, 
        "Excitation Energy (cm^-1)": None
    }

    file_path = ""
    if len(parent_directory) != 0:
        file_path += parent_directory + os.sep
    
    file_path += f"{prefix}{file_name}{suffix}.{file_extension}"

    if not os.path.exists(file_path):
        log_print(f"INFO: {file_path} doesn't exist.")
        return

    log_print(f"INFO: Reading from {file_path}...")

    # Gather General Data Info
    general_info = __get_general_job_info(file_path)
    #Gather cclib Info
    cclib_data = cclib.io.ccread(file_path)

    log_print(f"INFO: Completed reading data from {file_path}!")

    #print(general_info)
    for i, label in enumerate(["File Job Type", "XCF", "Basis Set", "Date of Completion",
                               "Route Section", "Job Title", "Charge, Mulitplicity", "TD-root", "TD-nstates",
                               "Route Job Type", "Route Solvent", "Route Solvent Method"]):
        all_data[label] = general_info[i]
    
    if type:
        log_print(f"INFO: Job type for {file_path} set from arugments. Set to {type}.")
        all_data["Job Type"] = type.upper()
    else:
        all_data["Job Type"] = all_data["Route Job Type"]

    if solvent:
        log_print(f"INFO: Solvent for {file_path} set from arugments. Set to {solvent}.")
        all_data["Solvent"] = solvent
    else:
        all_data["Solvent"] = all_data["Route Solvent"]

    if solvent_method:
        log_print(f"INFO: Solvent Method for {file_path} set from arugments. Set to {solvent_method}.")
        all_data["Solvent Method"] = solvent_method
    else:
        all_data["Solvent Method"] = all_data["Route Solvent Method"]

    # DIPOLE MOMENTS
    dipole_moments = None
    try:
        dipole_moments = cclib_data.moments
    except AttributeError:
        log_print(f"Warning: Dipole Moments Not Found for {file_path}")

    if dipole_moments is not None:
        all_data["Dipole Moment - X (Debye)"] = dipole_moments[1][0]
        all_data["Dipole Moment - Y (Debye)"] = dipole_moments[1][1]
        all_data["Dipole Moment - Z (Debye)"] = dipole_moments[1][2]
        all_data["Dipole Moment - Norm (Debye)"] = np.linalg.norm(dipole_moments[1])

    # TRANSITION DIPOLES
    transition_dipoles = None
    try:
        transition_dipoles = cclib_data.etdips * MyConstants.au_to_dyebye # cclib returns in AU - convert all to debye
    except AttributeError:
        if all_data["Job Type"] == "TD":
            raise Exception(log_print("ERROR: TD Job detected, but no transtion dipoles detected"))
        log_print(f"INFO: No transition dipole data for {file_path}", print_to_consule=verbose)
    
    if transition_dipoles is not None:
        all_data["Transition Dipoles - X (Debye)"] = [i[0] for i in transition_dipoles]
        all_data["Transition Dipoles - Y (Debye)"] = [i[1] for i in transition_dipoles]
        all_data["Transition Dipoles - Z (Debye)"] = [i[2] for i in transition_dipoles]
        all_data["Transition Dipoles - Norm (Debye)"] = [np.linalg.norm(i) for i in transition_dipoles]

    # OSCILLATOR STRENGTHS
    transition_oscillator = None
    try:
        transition_oscillator  = cclib_data.etoscs
    except AttributeError:
        if all_data["Job Type"] == "TD":
            raise Exception(log_print("ERROR: TD Job detected, but no transtion dipoles detected"))
        log_print(f"INFO: No transition oscillator strength data for {file_path}", print_to_consule=verbose)

    all_data["Transition Oscillator Strenths"] = transition_oscillator

    # SCF ENERGY
    scf_energy = None
    try:
        scf_energy = cclib_data.scfenergies
    except AttributeError:
        raise Exception(log_print(f"ERROR: No SCF Energy Found for {file_path}"))
    
    all_data["SCF Energy (eV)"] = scf_energy[-1]

    #Exciation Energies
    exciation_energies = None
    try:
        exciation_energies = cclib_data.etenergies
    except AttributeError:
        log_print(f"INFO: No excitation energery data for {file_path}", print_to_consule=verbose)

    if exciation_energies is not None:
        all_data["Excitation Energy (cm^-1)"] = exciation_energies
        all_data["Excitation Wavelength (nm)"] = (exciation_energies **-1) * 10**7 

    """print("{")
    for x in all_data:
        print("   ", x, ":", all_data[x])
    print ("}")"""

    return all_data

def _get_one_ground_excited_compare_data(filename_matches : pd.DataFrame, verbose: bool) -> list:
    """ TODO:  ADD FUNCTIONALITY TO DETERMINE SOLVATION ENERGY. """
    return

def compute_all_vacuum_solvent_compare_data(all_one_file_data : pd.DataFrame, verbose: bool) -> list:
    """ NOT COMPLETE. Intended to process data to generate any data that requires a comparison
     between vaccum and solvent.  """

    #ADD FUNCTIONALITY TO DETERMINE SOLVATION ENERGY. "
    vacuum_solvent_compare_data = []
    for file_name in [x for x in all_one_file_data["File Name"].unique()]:
        file_and_solvent_matches =  all_one_file_data.loc[(all_one_file_data["File Name"] == file_name)]
        compare_data = _get_one_ground_excited_compare_data(file_and_solvent_matches, verbose)

        if compare_data is not None:
            vacuum_solvent_compare_data.extend(compare_data)

def _get_one_ground_excited_compare_data(solvent_filename_matches : pd.DataFrame, verbose: bool) -> list:
    """ When given a database where the solvent, filename, and solvent method are the same, gets
      gets various data from comparing ground and excited state calcuations. Returns a list of 
         dictionaries with processed data and job info.    """

    # Need at least two to compare. 
    if len(solvent_filename_matches.index) < 2:
        return

    multifile_data_templete = {
        "File Name": None, 
        "Solvent": None,
        "Solvent Method": None,
        "Ground Group Index": None,
        "Ground Job Type": None,
        "Ground Group Prefix": None,
        "Ground Group Suffix": None,
        "Ground Group Note": None,
        "Ground Job Title": "",
        "Ground Route Section": "",
        "Ground XCF": "",
        "Ground Basis Set": "",
        "Excited Group Index": None,
        "Excited Job Type": None,
        "Excited Group Prefix": None,
        "Excited Group Suffix": None,
        "Excited Group Note": None,
        "Excited Job Title": "",
        "Excited Route Section": "",
        "Excited XCF": "",
        "Excited Basis Set": "",
        "Excited TD-root": None, 
        "Excited TD-nstates": None,
        "Difference Static Dipole - X (Debye)": None,
        "Difference Static Dipole - Y (Debye)": None,
        "Difference Static Dipole - Z (Debye)": None,
        "Difference Static Dipole - Norm (Debye)": None,
        "Angle Between Ground and Excited State Static Dipole (Degrees)": None,
        "Angle Between Root Transition Dipole and Difference Static Dipole (Degrees)": None,
        "Angle(s) Between Difference Staic Dipole and Transition Dipoles (Degrees)": None,
    }

    # For each row in Ground, find matching excited row, if it exisits
    output_data = []
    for grindex, ground_row in solvent_filename_matches.iterrows():
        if ground_row["Job Type"] not in ["OPT", "SP"]:
            continue
        
        excited_match = solvent_filename_matches.loc[(solvent_filename_matches["Job Type"] == "TD") | 
                                                     (solvent_filename_matches["Job Type"] == "TD-OPT")]
        
        for exindex, excited_match in excited_match.iterrows():
            one_compare_row = deepcopy(multifile_data_templete)
            one_compare_row["File Name"] = ground_row["File Name"]
            one_compare_row["Solvent Method"] = ground_row["Solvent Method"]
            one_compare_row["Solvent"] = ground_row["Solvent"]
            one_compare_row["Excited TD-root"] = excited_match["TD-root"]
            one_compare_row["Excited TD-nstates"] = excited_match["TD-nstates"]

            for name, data in zip(["Ground", "Excited"], [ground_row, excited_match]):
                one_compare_row[f"{name} Group Index"] = data["Group Index"]
                one_compare_row[f"{name} Group Prefix"] = data["Group Prefix"]
                one_compare_row[f"{name} Group Suffix"] = data["Group Suffix"]
                one_compare_row[f"{name} Job Type"] = data["Job Type"]
                one_compare_row[f"{name} Job Title"] = data["Job Title"]
                one_compare_row[f"{name} Route Section"] = data["Route Section"]
                one_compare_row[f"{name} XCF"] = data["XCF"]
                one_compare_row[f"{name} Basis Set"] = data["Basis Set"]

            # Get Difference Static Dipole
            difference_static_dipole = np.array(
                [   
                    excited_match["Dipole Moment - X (Debye)"] - ground_row["Dipole Moment - X (Debye)"],
                    excited_match["Dipole Moment - Y (Debye)"] - ground_row["Dipole Moment - Y (Debye)"],
                    excited_match["Dipole Moment - Z (Debye)"] - ground_row["Dipole Moment - Z (Debye)"]
                ]
            )

            one_compare_row["Difference Static Dipole - X (Debye)"] = difference_static_dipole[0]
            one_compare_row["Difference Static Dipole - Y (Debye)"] = difference_static_dipole[1]
            one_compare_row["Difference Static Dipole - Z (Debye)"] = difference_static_dipole[2]
            one_compare_row["Difference Static Dipole - Norm (Debye)"] = np.linalg.norm(difference_static_dipole)

            # Get Angles Between Transition Dipole and Difference Static Dipole
            all_angles = []
            for x, y, z in zip(excited_match["Transition Dipoles - X (Debye)"], 
                            excited_match["Transition Dipoles - Y (Debye)"], 
                            excited_match["Transition Dipoles - Z (Debye)"]):
                all_angles.append(angle_between_smaller(np.array([x,y,z]), difference_static_dipole))

            one_compare_row["Angle(s) Between Difference Staic Dipole and Transition Dipoles (Degrees)"] = np.array(all_angles)
            one_compare_row["Angle Between Root Transition Dipole and Difference Static Dipole (Degrees)"] = all_angles[int(excited_match["TD-root"]) - 1]

            # Get Angle Between Excited State and Ground State Static Dipole
            one_compare_row["Angle Between Ground and Excited State Static Dipole (Degrees)"] = angle_between(
                np.array([ground_row["Dipole Moment - X (Debye)"], ground_row["Dipole Moment - Y (Debye)"], 
                        ground_row["Dipole Moment - Z (Debye)"]]),
                np.array([excited_match["Dipole Moment - X (Debye)"], excited_match["Dipole Moment - Y (Debye)"], 
                        excited_match["Dipole Moment - Z (Debye)"]])
            )

            output_data.append(one_compare_row)

    return output_data
                
def compute_all_ground_excited_compare_data(all_one_file_data: pd.DataFrame, verbose) -> pd.DataFrame:
    """ Looks through the single-file date dataframe, and compares ground and excited state data. 
     Outputs a seperate dataframe with all data obtained from ground/excited comparison.  """

    # Data from comparing excited and ground data. (Delta_d, ext)
    # Only compare data with the same solvent, file name, and solvent method. 
    ground_excited_compare_data = []
    for file_name, solvent, solvent_method in [(x,y,z) for x in all_one_file_data["File Name"].unique() 
                                                for y in all_one_file_data["Solvent"].unique() 
                                                for z in all_one_file_data["Solvent Method"].unique()]:
        file_and_solvent_matches =  all_one_file_data.loc[(all_one_file_data["File Name"] == file_name) &
                                                          (all_one_file_data["Solvent"] == solvent) &
                                                          (all_one_file_data["Solvent Method"] == solvent_method)]
        compare_data = _get_one_ground_excited_compare_data(file_and_solvent_matches, verbose)

        if compare_data is not None:
            ground_excited_compare_data.extend(compare_data)


    return pd.DataFrame(ground_excited_compare_data)

def read_data_all_files(file_names : list, args: argparse.Namespace) -> pd.DataFrame:
    """Gets all data from output files, and returns a dataframe with all information.
    Does not get any data that required comparison between muliple output files. """

    number_of_groups = max(len(args.groupPrefixes), len(args.groupSuffixes))

    sub_group_types = []
    if len(args.groupTypes) == 0:
        log_print("INFO: No sub group types provided. ", print_to_consule=args.verbose)
        sub_group_types = [None] * number_of_groups
    elif len(args.groupTypes) != number_of_groups:
        raise Exception(log_print(f"ERROR: The number of provided group types, {len(args.groupTypes)}," 
                            f"does not match the provided number of groups, {number_of_groups}"))
    else:
        sub_group_types = args.groupTypes

    sub_group_prefixes = []
    if len(args.groupPrefixes) == 0:
        log_print("INFO: No sub group prefixes provided. ", print_to_consule=args.verbose)
        sub_group_prefixes = [""] * number_of_groups
    elif len(args.groupPrefixes) != number_of_groups:
        raise Exception(log_print(f"ERROR: The number of provided group prefixes, {len(args.groupTypes)}," 
                            f"does not match the provided number of groups, {number_of_groups}"))
    else:
        sub_group_prefixes = args.groupPrefixes

    sub_group_suffixes = []
    if len(args.groupSuffixes) == 0:
        log_print("INFO: No sub group suffixes provided. ", print_to_consule=args.verbose)
        sub_group_suffixes = [""] * number_of_groups
    elif len(args.groupSuffixes) != number_of_groups:
        raise Exception(log_print(f"ERROR: The number of provided group suffixes, {len(args.groupSuffixes)},"
                            f"does not match the number of groups, {number_of_groups}"))
    else:
        sub_group_suffixes = args.groupSuffixes

    sub_group_solvents = []
    if len(args.groupSolvents) == 0:
        log_print("INFO: No sub group solvents provided. ", print_to_consule=args.verbose)
        sub_group_solvents = [""] * number_of_groups
    elif len(args.groupSolvents) != number_of_groups:
        raise Exception(log_print(f"ERROR: The number of provided group solvents, {len(args.groupSolvents)},"
                            f"does not match the provided number of groups, {number_of_groups}"))
    else:
        sub_group_solvents = args.groupSolvents

    sub_group_solvent_methods = []
    if len(args.groupSolventMethods) == 0:
        log_print("INFO: No sub group solvent methods provided. ", print_to_consule=args.verbose)
        sub_group_solvent_methods = [""] * number_of_groups
    elif len(args.groupSolventMethods) != number_of_groups:
        raise Exception(log_print(f"ERROR: The number of provided group solvent methods, {len(args.groupSolventMethods)},"
                            f"does not match the provided number of groups, {number_of_groups}"))
    else:
        sub_group_solvent_methods = args.groupSolventMethods

    sub_group_notes = []
    if len(args.groupNotes) == 0:
        log_print("INFO: No sub group notes provided. ", print_to_consule=args.verbose)
        sub_group_notes = [""] * number_of_groups
    elif len(args.groupNotes) != number_of_groups:
        raise Exception(log_print(f"ERROR: The number of provided sub group notes, {len(args.groupNotes)},"
                            f"does not match the provided number of sub groups, {args.groupPrefixes}"))
    else:
        sub_group_notes = args.groupSolvents

    all_onefile_data = []
    group_index = 0
    for type, prefix, suffix, solvent, solvent_method, note in zip(sub_group_types, sub_group_prefixes, sub_group_suffixes,
                                                                   sub_group_solvents, sub_group_solvent_methods, sub_group_notes):
        gather_data = None
        for file in file_names:
            gather_data = _gather_data_one_file(
                args.parentDirectory, file, type, prefix, suffix, args.dataFileType, group_index, 
                solvent, solvent_method, note, args.verbose)
            
            if gather_data is not None:
                all_onefile_data.append(gather_data)
        group_index += 1
    
    if not all_onefile_data:
        raise Exception(log_print("ERROR: Dataframe is empty; No data was found."))

    dataframe = pd.DataFrame(all_onefile_data)

    #print(dataframe)

    return dataframe

def write_output_data(all_dataframes: list, list_of_filename: list, parent_directory: str, output_directory: str, verbose : bool):
    """Write each provided dateframe to a csv, with the coorponding filename. """

    for dataframe, file_name in zip(all_dataframes, list_of_filename):
        file_path = ""
        if parent_directory != "":
            file_path += parent_directory + os.sep
        if output_directory != "":
            file_path += output_directory + os.sep
        file_path += file_name + ".csv"

        dataframe.to_csv(file_path)

        log_print(f"INFO: Saved Data in {file_path}", verbose)

if __name__ == "__main__":

    args, raw_passed_args = process_arguments()
    
    create_output_directory(args.parentDirectory, args.outputDirectory, args.verbose)
    
    LOG_PRINT_OUTPUT = os.path.join(args.parentDirectory, args.outputDirectory, LOG_PRINT_OUTPUT)

    log_print("STARTING NOW...", print_to_consule= False, file_mode='w')
    log_print(f"VERSION: {VERSION}")

    #PRINT ARUGMENTS
    log_print(f"INFO: Raw Passed Arugments: {raw_passed_args}", args.verbose)
    log_print(f"INFO: Cleaned Passed Arugments: {args}", args.verbose)

    file_names = get_file_names(args)
    output_data = read_data_all_files(file_names, args)
    ground_excited_compare_data = compute_all_ground_excited_compare_data(output_data, args.verbose)
    write_output_data([output_data, ground_excited_compare_data], ["Single-File-Data", "Ground-Excited-Compare-Data"], 
                      args.parentDirectory, args.outputDirectory, args.verbose)
    