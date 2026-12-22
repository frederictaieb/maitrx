
#!/bin/bash


# ==================================================
# CHECK SYSTEM COMMAND
# ==================================================

check_command() {

    if ! command -v "$1" >/dev/null 2>&1; then
        echo "[ERROR] $1 is not installed"
        exit 1
    fi

    echo "[OK] $1"
}


# ==================================================
# CREATE PYTHON VIRTUAL ENVIRONMENT
# ==================================================

create_venv() {

    local venv_path="$1"
    local python_cmd="${2:-python3.12}"
    local system_packages="${3:-false}"

    local expected_version
    local current_version

    if ! command -v "$python_cmd" >/dev/null 2>&1; then
        echo "[ERROR] $python_cmd is not installed"
        return 1
    fi

    expected_version=$(
        "$python_cmd" -c \
        'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")'
    )

    if [ -d "$venv_path" ]; then

        if [ ! -x "$venv_path/bin/python" ]; then
            echo "[ERROR] Invalid environment: $venv_path"
            return 1
        fi

        current_version=$(
            "$venv_path/bin/python" -c \
            'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")'
        ) || return 1

        if [ "$current_version" != "$expected_version" ]; then

            echo "[ERROR] Incorrect Python version"
            echo "Environment: $venv_path"
            echo "Current: $current_version"
            echo "Expected: $expected_version"
            echo ""
            echo "Recreate with:"
            echo "  rm -rf $venv_path"

            return 1
        fi

        if [ "$system_packages" = "true" ] &&
           ! grep -q '^include-system-site-packages = true' \
               "$venv_path/pyvenv.cfg"; then

            echo "[ERROR] Environment needs system site packages"
            echo "Recreate with:"
            echo "  rm -rf $venv_path"

            return 1
        fi

        echo "[OK] Virtual environment exists (Python $current_version)"

    else

        if [ "$system_packages" = "true" ]; then
            "$python_cmd" -m venv \
                --system-site-packages "$venv_path"
        else
            "$python_cmd" -m venv "$venv_path"
        fi

        echo "[OK] Virtual environment created (Python $expected_version)"

    fi
}


# ==================================================
# INSTALL PYTHON DEPENDENCIES
# ==================================================

install_requirements() {

    local venv_path="$1"
    local requirements="$2"

    if [ ! -f "$requirements" ]; then
        echo "[ERROR] Requirements not found: $requirements"
        return 1
    fi

    "$venv_path/bin/python" -m pip install --upgrade pip

    "$venv_path/bin/python" -m pip install -r "$requirements"
}


# ==================================================
# CONFIGURE NVIDIA LIBRARIES
# ==================================================

configure_nvidia_libraries() {

    local venv_path="$1"

    if [ "$(uname -s)" != "Linux" ]; then
        return 0
    fi

    local nvidia_dir="$(pwd)/$venv_path/lib/python3.12/site-packages/nvidia"

    if [ -d "$nvidia_dir" ]; then

        local nvidia_libs

        nvidia_libs=$(
            find "$nvidia_dir" \
                -type d -name lib | paste -sd ':' -
        )

        if [ -n "$nvidia_libs" ]; then

            export LD_LIBRARY_PATH="$nvidia_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

            echo "[OK] NVIDIA libraries configured"
        fi
    fi
}
