while true; do

    clear

    echo "===== TASKS ====="

    curl -s http://127.0.0.1:8007/api/health/tasks \
        | python3 -m json.tool

    echo "===== MODELS ====="

    curl -s http://127.0.0.1:8007/api/health/models \
        | python3 -m json.tool

    echo "===== RESOURCES ====="

    curl -s http://127.0.0.1:8007/api/health/gpu \
        | python3 -m json.tool

    sleep 2

done
