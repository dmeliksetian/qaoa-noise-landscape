"""
Settings shared by the scripts in this repository.

DEFAULT_ACCOUNT is the name of the saved qiskit-ibm-runtime account
(QiskitRuntimeService.save_account(name=...)) that the scripts use unless
--account is given. It decides which IBM Quantum instance runs, and pays for,
the jobs. Set the environment variable QNL_IBM_ACCOUNT to change it locally.
"""
import os

DEFAULT_ACCOUNT = os.environ.get('QNL_IBM_ACCOUNT', 'ibm_cloud_account')
