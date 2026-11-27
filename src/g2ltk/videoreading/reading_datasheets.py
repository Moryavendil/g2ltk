from typing import Optional, Any, List
import os # to navigate in the directories
import numpy as np
import pandas as pd

from .. import customlog

from . import generate_dataset_path, find_available_videos

# The names g2ltk.videoreading imports from this module: add new public functions here and to that import
__all__ = ['possible_acquisition_column_name', 'generate_dataworkbook_path', 'get_metainfo',
           'get_acquisition_titles', 'load_or_create_worksheet', 'overwrite_datasheet']

# a worksheet is part of an excel workbook
__dataworkbook_name_default__ = 'dataworkbook'
__dataworkbook_metasheet_name_default__ = 'metainfo'
__dataworkbook_acquisition_column_name_default__ = 'acquisition'

possible_acquisition_column_name = ['title', 'acquisition_title']

def generate_dataworkbook_path(dataset:str, root_path:Optional[str] = None) -> str:
    """
    Returns the path of the workbook (xlsx or ods) of a dataset.

    It is the file named dataworkbook.xlsx (or dataworkbook.ods), else the only xlsx or ods file of the dataset.

    Parameters
    ----------
    dataset : str
        name of the dataset
    root_path : str, optional
        folder containing the dataset. The default is the one set with set_default_root_path.

    Returns
    -------
    str

    Raises
    ------
    FileNotFoundError
        If the dataset has no workbook.
    ValueError
        If the dataset has several workbooks, none named dataworkbook.
    """
    dataset_path = generate_dataset_path(dataset, root_path=root_path)

    ext = '.xlsx'
    xlsx_spreadsheets = [f[:-len(ext)] for f in os.listdir(dataset_path) if os.path.isfile(os.path.join(dataset_path, f)) and f.endswith(ext)]
    xlsx_spreadsheets.sort()

    ext = '.ods'
    ods_spreadsheets = [f[:-len(ext)] for f in os.listdir(dataset_path) if os.path.isfile(os.path.join(dataset_path, f)) and f.endswith(ext)]
    ods_spreadsheets.sort()

    datasheet_name = None

    # First, we try the default name
    global __dataworkbook_name_default__
    if os.path.isfile(os.path.join(dataset_path, __dataworkbook_name_default__ + '.xlsx')):
        datasheet_name = __dataworkbook_name_default__ + '.xlsx'
    elif os.path.isfile(os.path.join(dataset_path, __dataworkbook_name_default__ + '.ods')):
        customlog.log_warning('Old format .ods used, consider upgrading to .xlsx')
        datasheet_name = __dataworkbook_name_default__ + '.ods'
    elif len(xlsx_spreadsheets) == 1 and len(ods_spreadsheets) == 0:
        datasheet_name = xlsx_spreadsheets[0] + '.xlsx'
        customlog.log_warning(f'Name of datasheet is "{datasheet_name}", consider changing to "{__dataworkbook_name_default__ + ".xlsx"}" for consistency')
    elif len(xlsx_spreadsheets) == 0 and len(ods_spreadsheets) == 1:
        datasheet_name = ods_spreadsheets[0] + '.ods'
        customlog.log_warning(f'Name of datasheet is "{datasheet_name}", consider changing to "{__dataworkbook_name_default__ + ".xlsx"}" for consistency')
    elif len(xlsx_spreadsheets) == 0 and len(ods_spreadsheets) == 0:
        raise FileNotFoundError(f'No workbook (xlsx or ods file) in the dataset {dataset} ({dataset_path}).')
    else:
        raise ValueError(f'Too many workbooks in the dataset {dataset}: {xlsx_spreadsheets + ods_spreadsheets}. '
                         f'Name the one to use "{__dataworkbook_name_default__}.xlsx".')
    datasheet_path = os.path.join(dataset_path, datasheet_name)
    return datasheet_path

def get_metainfo(dataset:str, root_path:Optional[str] = None) -> pd.DataFrame:
    """Reads the sheet describing the acquisitions in the workbook of a dataset."""
    datasheet_path = generate_dataworkbook_path(dataset, root_path=root_path)

    datasheet_file = pd.ExcelFile(datasheet_path)
    global __dataworkbook_metasheet_name_default__
    if __dataworkbook_metasheet_name_default__ in datasheet_file.sheet_names:
        metasheet_name = __dataworkbook_metasheet_name_default__
    else:
        metasheet_name = datasheet_file.sheet_names[0]
        customlog.log_warning(f'Name of the metainfo sheet is {metasheet_name}, consider changing to "{__dataworkbook_metasheet_name_default__}" for consistency.')

    metainfo = pd.read_excel(datasheet_file, sheet_name=metasheet_name, skiprows=2)
    return metainfo

def get_acquisition_titles(dataset:str, root_path:Optional[str] = None) -> np.ndarray:
    """Returns the names of the acquisitions listed in the workbook of a dataset."""
    metainfo = get_metainfo(dataset, root_path=root_path)

    meaningful_keys = [key for key in metainfo.keys() if 'unnamed' not in key.lower()]

    acquisition_title_key = __dataworkbook_acquisition_column_name_default__
    if not __dataworkbook_acquisition_column_name_default__ in meaningful_keys:
        for colname in possible_acquisition_column_name:
            if colname in meaningful_keys:
                acquisition_title_key = colname
                customlog.log_warning(f"Name of the acquisition_title column is '{acquisition_title_key}', consider changing to '{__dataworkbook_acquisition_column_name_default__}' for consistency.")
                break
        if acquisition_title_key not in possible_acquisition_column_name:
            raise KeyError(f"The metainfo sheet of the dataset {dataset} has no column "
                           f"'{__dataworkbook_acquisition_column_name_default__}' (nor {possible_acquisition_column_name})")
    valid = metainfo[acquisition_title_key].astype(str) != 'nan'

    acquisition_titles:np.ndarray = metainfo[acquisition_title_key][valid].to_numpy()

    all_videos:List[str] = find_available_videos(dataset=dataset, root_path=root_path)

    for real_video in all_videos:
        if real_video not in acquisition_titles:
            if not real_video.endswith('_gcv'):
                customlog.log_warning(f"Video '{real_video}' seems to exist but not be recorded in the datasheet")

    for listed_video in acquisition_titles:
        if listed_video not in all_videos:
            customlog.log_warning(f"Video '{listed_video}' is listed in the datasheet but does not seem to exit.")

    return acquisition_titles

def load_or_create_worksheet(dataset:str, sheet_name:str, columns:Optional[List[str]]=None,
                             root_path:Optional[str] = None) -> pd.DataFrame:
    """Returns a sheet of the workbook of a dataset, created with the given columns if needed."""
    workbook_path = generate_dataworkbook_path(dataset, root_path=root_path)

    datasheet_file = pd.ExcelFile(workbook_path)
    if sheet_name in datasheet_file.sheet_names:
        customlog.log_debug(f'Found worksheet {sheet_name} for dataset {dataset}.')
        datasheet:pd.DataFrame = pd.read_excel(workbook_path, sheet_name=sheet_name)
        existing_sheet_keys = [key for key in datasheet.keys()]
        customlog.log_debug(f'Existing sheet columns: {existing_sheet_keys}.')
        if columns is not None:
            customlog.log_debug(f'Wanted columns: {columns}.')
            unexisting_wanted_key = []
            for wanted_key in columns:
                if wanted_key not in existing_sheet_keys:
                    unexisting_wanted_key.append(wanted_key)
                    customlog.log_warning(f"Worksheet {sheet_name} does not contain column {wanted_key}.")
            if len(unexisting_wanted_key) > 0:
                    # # Old behaviour : just fail.
                    # customlog.log_error(f"Operation impossible: Worksheet {sheet_name} does not contain columns {unexisting_wanted_key}")
                    # return None

                    # New behaviour : we add the missing columns
                    acquisition_titles = get_acquisition_titles(dataset, root_path=root_path)
                    for wanted_key in unexisting_wanted_key:
                        datasheet[wanted_key] = np.full(len(acquisition_titles), np.nan)
                    overwrite_datasheet(dataset, datasheet, sheet_name=sheet_name, root_path=root_path)
                    customlog.log_warning(f"Added columns {unexisting_wanted_key} to worksheet {sheet_name}.")
    else:
        # We must create the sheet ourselves
        acquisition_titles = get_acquisition_titles(dataset, root_path=root_path)
        datadict = {__dataworkbook_acquisition_column_name_default__: acquisition_titles}
        for column in (columns or []):
            datadict[column] = np.full(len(acquisition_titles), np.nan)

        datasheet = pd.DataFrame(datadict)

        with pd.ExcelWriter(workbook_path, engine='openpyxl', mode='a', if_sheet_exists='error') as writer:
            datasheet.to_excel(writer, sheet_name=sheet_name, index=False)
        customlog.log_info(f'Created worksheet named {sheet_name} for dataset {dataset}.')
        customlog.log_debug(f'worksheet {sheet_name} has columns {columns}')

    return pd.read_excel(workbook_path, sheet_name=sheet_name)


def overwrite_datasheet(dataset:str, datasheet:pd.DataFrame, sheet_name:str, root_path:Optional[str] = None):
    """Writes a DataFrame in a sheet of the workbook of a dataset, replacing it."""
    workbook_path = generate_dataworkbook_path(dataset, root_path=root_path)

    with pd.ExcelWriter(workbook_path, engine='openpyxl', mode='a', if_sheet_exists='replace') as writer:
        datasheet.to_excel(writer, sheet_name=sheet_name, index=False)
