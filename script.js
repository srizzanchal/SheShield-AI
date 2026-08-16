async function checkMessage() {
    const message = document.getElementById("message").value;

    if (message.trim() === "") {
        alert("Please enter a message!");
        return;
    }

    try {
        const response = await fetch("http://127.0.0.1:5000/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                message: message
            })
        });

        const data = await response.json();

        const result = document.getElementById("result");
        const confidence = document.getElementById("confidence");

        if (data.prediction === "Unsafe") {
            result.innerHTML = "🚨 Unsafe Message";
            result.style.color = "red";
        } else {
            result.innerHTML = "✅ Safe Message";
            result.style.color = "green";
        }

        if (confidence && data.confidence) {
            confidence.innerHTML =
                "Confidence: " + (data.confidence * 100).toFixed(2) + "%";
        }

    } catch (error) {
        alert("Backend is not running!");
        console.log(error);
    }
}

function sendSOS() {
    if (navigator.geolocation) {

        navigator.geolocation.getCurrentPosition(function(position) {

            let lat = position.coords.latitude;
            let lon = position.coords.longitude;

            alert("🚨 SOS Activated!\nLocation Captured.");

            window.open(
                `https://www.google.com/maps?q=${lat},${lon}`,
                "_blank"
            );

        }, function() {
            alert("Location permission denied!");
        });

    } else {
        alert("Geolocation is not supported.");
    }
}