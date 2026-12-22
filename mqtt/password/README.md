# MQTT live password file

Create `passwd` with Mosquitto's password tool:

```powershell
docker run --rm -v "${PWD}/mqtt/password:/password" eclipse-mosquitto:2.0 `
  mosquitto_passwd -c /password/passwd <username>
```

Add gateway users according to the deployment ACL policy, then set the matching backend gateway credentials in the live environment. Do not commit `passwd`; it is local deployment material.
