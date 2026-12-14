import os
import socket

from envs.site_config import CONFIG

try:
    from BaserowAPI.LG_API_token import baserow_token, baserow_logger_token
except ImportError:
    baserow_logger_token = ''
    baserow_token = 'cdjpgHN7Ipi08Ju829xbxCR7e3ARgGgk'
    # print('No tokens found, BaseRow can be used with basic read-only access.')
    # print('For full Baserow and LabGuru access, create a LG_API_token.py file in BaserowAPI.')
    # print('Do not push your tokens file to GitHub (do not commit to repo)')

# The environment variable takes precedence over LG_API_token.py. In a Windows terminal, run:
# setx BASEROW_LOGGER_TOKEN "<token>"
baserow_logger_token = os.environ.get('BASEROW_LOGGER_TOKEN') or baserow_logger_token

# Token that may edit the mice table. Only SetFirstSurgery uses it (run by SurgeryDB); everything else uses the
# tokens above. In a Windows terminal, run:
# setx BASEROW_SURGERY_TOKEN "<token>"
baserow_surgery_token = os.environ.get('BASEROW_SURGERY_TOKEN', '')

# Token that may edit the Task field of the sessions table. Only SetTask uses it, run by the job queue manager to move
# Task forward after MotionCorrect, PullSignals and ProcessROIs jobs. In a terminal of the manager's account, run:
# setx BASEROW_TASK_TOKEN "<token>"
baserow_task_token = os.environ.get('BASEROW_TASK_TOKEN', '')

try:
    from BaserowAPI.LG_API_token import token as lg_token
except ImportError:
    lg_token = ''
# LabGuru tokens expire; set a new one in a Windows terminal with:
# setx LABGURU_TOKEN "<token>"
lg_token = os.environ.get('LABGURU_TOKEN') or lg_token


select_fields = ( #fields that can't be copied json to json when duplicating entries:
    # need to be set as int of the code, or string of the value
    'Channels', 'MarkPoints',
    'Voltage0', 'Voltage1', 'Voltage2', 'Voltage3', 'Voltage4',
    'Project', 'BeltType',
    # 'Task' #Task is not included, because this is set as text value,
    'Drug',
)

on_server = socket.gethostname().lower() == CONFIG.job_queue['server'].lower()
baserow_url = CONFIG.baserow['url_on_server' if on_server else 'url']

config = {
    "http": baserow_url,
    "api_token": baserow_token,
    "logger_token": baserow_logger_token,
    "surgery_token": baserow_surgery_token,
    "surgery_field": "FirstSurgeryDate",  # date field of the mice table
    "task_token": baserow_task_token,
    "lg_token": lg_token,
    "session_url": f"{baserow_url}/api/database/rows/table/490/?user_field_names=true",
    "mice_url": f"{baserow_url}/api/database/rows/table/492/?user_field_names=true",
    "log_url": f"{baserow_url}/api/database/rows/table/540/?user_field_names=true",
    "excl_url": f"{baserow_url}/api/database/rows/table/545/?user_field_names=true",
    "FieldID": {
        'Task': 4639,
        'Mouse.ID': 4616,
        'InclTag': 4519,
        'Project': 4637,
        'Image.ID': 4517,
        'Archive': 5011,
        'User': 5020,
    },
    "LogID": {
        'Name': 4995,
        'Message': 4996,
        'Class': 4998,
        'Created on': 4999
    },
    "ExclID": {
        'Name': 5024,
        'Exclusion': 5028,
    },
    "MouseID": {
        'Mouse.ID': 4570,
    },
    "lg_api_root": "https://my.labguru.com/",
    "lg_mice_url": "https://my.labguru.com/api/v1/biocollections/Mice",
    "lg_protocol_url": "https://my.labguru.com/api/v1/protocols",
    "select_fields": select_fields,
    "drop_fields": ('id', 'order', 'TimeCreated'),
}
