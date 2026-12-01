#!/usr/bin/env bash
set -euo pipefail

echo "Waiting for vec-eval-mongod to accept connections..."
until mongosh "mongodb://vec-eval-mongod:27017/?directConnection=true" --quiet --eval "db.adminCommand('ping').ok" >/dev/null 2>&1; do
  sleep 2
done

echo "Initializing replica set rs0 and creating benchmark users..."
mongosh "mongodb://vec-eval-mongod:27017/?directConnection=true" --quiet <<'EOF'
try {
  rs.status();
  print("Replica set already initialized.");
} catch (e) {
  rs.initiate({
    _id: "rs0",
    members: [{ _id: 0, host: "vec-eval-mongod:27017" }]
  });
  print("Initiated rs0, waiting for PRIMARY...");
}
EOF

until mongosh "mongodb://vec-eval-mongod:27017/?directConnection=true" --quiet --eval "rs.isMaster().ismaster" | grep -q "true"; do
  sleep 2
done

mongosh "mongodb://vec-eval-mongod:27017/?directConnection=true" --quiet <<EOF
const adminDb = db.getSiblingDB("admin");
try {
  adminDb.createUser({
    user: "${MONGO_ADMIN_USER:-veceval}",
    pwd: "${MONGO_ADMIN_PASSWORD:-veceval}",
    roles: [{ role: "root", db: "admin" }]
  });
  print("Created admin user.");
} catch (e) {
  print("Admin user may already exist: " + e.message);
}
adminDb.auth("${MONGO_ADMIN_USER:-veceval}", "${MONGO_ADMIN_PASSWORD:-veceval}");
try {
  adminDb.createUser({
    user: "mongotUser",
    pwd: "${MONGOT_PASSWORD:-mongotpass}",
    roles: [
      { role: "searchCoordinator", db: "admin" },
      { role: "readAnyDatabase", db: "admin" }
    ]
  });
  print("Created mongotUser.");
} catch (e) {
  print("mongotUser may already exist: " + e.message);
}
EOF
echo "MongoDB Replica Set and users initialized."
