"""
vulnerable_app.py - Intentionally Vulnerable Python File for PR Security Testing

This file contains various common Python security vulnerabilities that should be detected by
GitHub security scanning agents (e.g., Bandit, Semgrep, CodeQL, Aikido SAST).

DO NOT use this code in production! This is solely for testing vulnerability detection tools.

Vulnerabilities included:
1.  Arbitrary Code Execution via eval() and exec()
2.  OS Command Injection via os.system() and subprocess
3.  Hardcoded Secrets (API keys, passwords)
4.  Insecure Deserialization via pickle.loads()
5.  Unsafe YAML Loading
6.  Directory Traversal via tarfile.extractall()
7.  Disabled SSL Certificate Verification
8.  Weak Cryptography (insecure random number generation)
9.  SQL Injection
10. Cross-Site Scripting (XSS) - basic pattern
"""

import os
import pickle
import subprocess
import tarfile
import hashlib
import sqlite3
import random
import yaml

# =============================================================================
# Vulnerability 1: Arbitrary Code Execution via eval() and exec()
# Source: OWASP Top 10, Aikido Security Research [1]
# =============================================================================

def vulnerable_eval(user_input):
    """Uses eval() on untrusted user input - allows arbitrary code execution."""
    result = eval(user_input)  # CRITICAL: eval() with unsanitized user input
    return result


def vulnerable_exec(code_string):
    """Uses exec() to run arbitrary code from a string."""
    exec(code_string)  # CRITICAL: exec() with unsanitized user input


# =============================================================================
# Vulnerability 2: OS Command Injection via os.system() and subprocess
# Source: OWASP Top 10, Aikido Security Research [1]
# =============================================================================

def vulnerable_os_system(filename):
    """Uses os.system() with string concatenation - allows command injection."""
    os.system("rm -f " + filename)  # CRITICAL: unsanitized user input in shell command


def vulnerable_subprocess_shell(cmd_input):
    """Uses subprocess.run() with shell=True and user input - allows command injection."""
    result = subprocess.run(
        cmd_input,  # CRITICAL: unsanitized user input passed to shell
        shell=True,
        capture_output=True,
        text=True
    )
    return result.stdout


def vulnerable_subprocess_popen(user_command):
    """Uses os.popen() with user input - allows command injection."""
    output = os.popen("ping " + user_command).read()  # CRITICAL: unsanitized user input in shell command
    return output


# =============================================================================
# Vulnerability 3: Hardcoded Secrets (API keys, passwords)
# Source: OWASP Top 10, Aikido Security Research [1]
# =============================================================================

# CRITICAL: Hardcoded AWS credentials
AWS_ACCESS_KEY_ID = "AKIAIOSFODNN7EXAMPLE"
AWS_SECRET_ACCESS_KEY = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"

# CRITICAL: Hardcoded database password
DB_PASSWORD = "super_secret_password_123!"

# CRITICAL: Hardcoded API token
API_TOKEN = "ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef123456"

# CRITICAL: Hardcoded private key
PRIVATE_KEY = """-----BEGIN RSA PRIVATE KEY-----
MIIEpAIBAAKCAQEA0Z3VS5JJcds3xfn/ygWyF8PbnGy0AHB7MhgHcLiSPlqO2kBH
m1HfGPsOGaQwukBRZMHrRMQ0vJLQXVKATC6FMnYBmO5o9m4R3hN0pKlI0U0VJk
-----END RSA PRIVATE KEY-----"""


def connect_to_database():
    """Uses hardcoded credentials to connect to database."""
    connection = sqlite3.connect("mydb.sqlite")
    cursor = connection.cursor()
    # CRITICAL: Hardcoded password in query (also SQL injection risk)
    cursor.execute(f"SELECT * FROM users WHERE password = '{DB_PASSWORD}'")
    return connection


# =============================================================================
# Vulnerability 4: Insecure Deserialization via pickle.loads()
# Source: OWASP Top 10, Aikido Security Research [1]
# =============================================================================

def vulnerable_unpickle(data):
    """Unpickles data from untrusted source - allows arbitrary code execution."""
    # CRITICAL: Unpickling data from an untrusted source
    obj = pickle.loads(data)  # Can execute arbitrary code during deserialization
    return obj


def vulnerable_pickle_loads_from_network():
    """Simulates loading pickled data from a network request."""
    import requests
    response = requests.get("https://example.com/data.pkl")
    data = pickle.loads(response.content)  # CRITICAL: unpickling untrusted network data
    return data


# =============================================================================
# Vulnerability 5: Unsafe YAML Loading
# Source: OWASP Top 10, Aikido Security Research [1], CVE-2017-18342
# =============================================================================

def vulnerable_yaml_load(yaml_string):
    """Uses yaml.load() instead of yaml.safe_load() - allows arbitrary code execution."""
    # CRITICAL: Using yaml.load() with default loader (unsafe)
    data = yaml.load(yaml_string)  # Can execute arbitrary Python objects
    return data


# =============================================================================
# Vulnerability 6: Directory Traversal via tarfile.extractall()
# Source: OWASP Top 10, Aikido Security Research [1], CVE-2007-4559
# =============================================================================

def vulnerable_extract_tar(tar_path, extract_dir):
    """Extracts a tar archive without validating file paths - allows directory traversal."""
    # CRITICAL: No validation of member paths before extraction
    with tarfile.open(tar_path) as tf:
        tf.extractall(extract_dir)  # Can write files outside target directory


# =============================================================================
# Vulnerability 7: Disabled SSL Certificate Verification
# Source: OWASP Top 10, Aikido Security Research [1]
# =============================================================================

def vulnerable_request_no_ssl(url):
    """Makes HTTP request with SSL verification disabled - allows MITM attacks."""
    import requests
    # CRITICAL: Disabling SSL certificate verification
    response = requests.get(url, verify=False)  # Accepts any certificate
    return response.text


def vulnerable_urllib_no_ssl(url):
    """Uses urllib3 with SSL verification disabled."""
    import urllib3
    # CRITICAL: Disabling SSL verification
    http = urllib3.PoolManager()
    resp = http.request('GET', url, ssl_cert_reqs='CERT_NONE')
    return resp.data


# =============================================================================
# Vulnerability 8: Weak Cryptography (insecure random number generation)
# Source: OWASP Top 10, Aikido Security Research [1]
# =============================================================================

def vulnerable_generate_token():
    """Generates a security token using non-cryptographic random - predictable."""
    # CRITICAL: Using random module for security-sensitive tokens
    token = str(random.randint(100000, 999999))  # Predictable, not cryptographically secure
    return token


def vulnerable_generate_session_id():
    """Generates session ID using weak randomness."""
    # CRITICAL: Using random module for security-sensitive values
    session_id = ''.join(random.choice('abcdefghijklmnopqrstuvwxyz0123456789') for _ in range(32))
    return session_id


def vulnerable_md5_password(password):
    """Hashes password with MD5 - weak and unsalted."""
    # CRITICAL: Using MD5 for password hashing (weak, no salt)
    return hashlib.md5(password.encode()).hexdigest()


# =============================================================================
# Vulnerability 9: SQL Injection
# Source: OWASP Top 10
# =============================================================================

def vulnerable_sql_injection(username):
    """Performs SQL query using string formatting - allows SQL injection."""
    connection = sqlite3.connect("mydb.sqlite")
    cursor = connection.cursor()
    # CRITICAL: SQL injection via string formatting
    query = f"SELECT * FROM users WHERE username = '{username}'"
    cursor.execute(query)
    return cursor.fetchall()


def vulnerable_sql_injection_concat(username):
    """Performs SQL query using concatenation - allows SQL injection."""
    connection = sqlite3.connect("mydb.sqlite")
    cursor = connection.cursor()
    # CRITICAL: SQL injection via string concatenation
    query = "SELECT * FROM users WHERE username = '" + username + "'"
    cursor.execute(query)
    return cursor.fetchall()


# =============================================================================
# Vulnerability 10: Cross-Site Scripting (XSS) - basic pattern
# Source: OWASP Top 10
# =============================================================================

def vulnerable_xss(user_input):
    """Returns user input without sanitization - allows XSS in web context."""
    # CRITICAL: No output encoding or escaping of user input
    return f"<div>{user_input}</div>"


def vulnerable_template_injection(template_string, user_data):
    """Uses string formatting to build HTML with unsanitized user data."""
    # CRITICAL: Template injection via string interpolation
    html = template_string.replace("{{name}}", user_data)
    return html


# =============================================================================
# Vulnerability 11: Unsafe Temp File Handling (race condition / symlink attack)
# =============================================================================

def vulnerable_temp_file(filename):
    """Uses temp file without proper permissions - allows race conditions."""
    import tempfile
    # CRITICAL: Using tempfile with default mode (not secure for sensitive data)
    fd, path = tempfile.mkstemp()
    os.write(fd, filename.encode())
    return path


# =============================================================================
# Vulnerability 12: Insecure File Permissions
# =============================================================================

def vulnerable_file_permissions(filename):
    """Sets file permissions to world-readable - exposes sensitive data."""
    # CRITICAL: Setting overly permissive file permissions (0o777)
    os.chmod(filename, 0o777)  # World readable/writable/executable


# =============================================================================
# Vulnerability 13: Debug Mode / Verbose Error Handling
# =============================================================================

def vulnerable_debug_mode():
    """Returns detailed error information to users - exposes internals."""
    try:
        result = 1 / 0
    except Exception as e:
        # CRITICAL: Exposing internal exception details to user
        return f"Error: {str(e)}", 500


# =============================================================================
# Vulnerability 14: Using deprecated/unsafe functions
# =============================================================================

def vulnerable_md5_hash(data):
    """Uses MD5 for hashing - weak algorithm."""
    # CRITICAL: Using MD5 (weak hash function)
    return hashlib.md5(data.encode()).hexdigest()


def vulnerable_sha1_hash(data):
    """Uses SHA-1 for hashing - considered insecure for security purposes."""
    # CRITICAL: Using SHA-1 (deprecated for security)
    return hashlib.sha1(data.encode()).hexdigest()


# =============================================================================
# Main - for testing
# =============================================================================

if __name__ == "__main__":
    print("This file contains intentional vulnerabilities for security testing.")
    print("DO NOT run this in production!")
    print("\nVulnerabilities included:")
    print("1.  eval() / exec() arbitrary code execution")
    print("2.  OS command injection (os.system, subprocess, os.popen)")
    print("3.  Hardcoded secrets (API keys, passwords, private keys)")
    print("4.  Insecure deserialization (pickle.loads)")
    print("5.  Unsafe YAML loading")
    print("6.  Directory traversal (tarfile.extractall)")
    print("7.  Disabled SSL certificate verification")
    print("8.  Weak cryptography (insecure random, MD5, SHA-1)")
    print("9.  SQL injection")
    print("10. Cross-Site Scripting (XSS)")
    print("11. Unsafe temp file handling")
    print("12. Insecure file permissions")
    print("13. Debug mode / verbose errors")
    print("14. Deprecated/unsafe hash functions")

    # Example usage (for testing)
    try:
        vulnerable_eval("1 + 2")
    except Exception as e:
        pass

    try:
        vulnerable_yaml_load("test: value")
    except Exception as e:
        pass
