#!/usr/bin/env bash
set -euo pipefail

# Runs with network_mode: "service:mongod" so 127.0.0.1 triggers MongoDB's localhost exception
LOCAL_URI="mongodb://127.0.0.1:27017/?directConnection=true"
MEMBER_HOST="${MONGO_MEMBER_HOST:-vec-eval-mongod:27017}"

echo "Waiting for mongod on 127.0.0.1:27017..."
until mongosh "${LOCAL_URI}" --quiet --eval "db.adminCommand('ping').ok" >/dev/null 2>&1; do
  sleep 1
done

echo "Initializing replica set rs0 (${MEMBER_HOST})..."
mongosh "${LOCAL_URI}" --quiet --eval "
  try {
    rs.status();
    print('Replica set already initialized.');
  } catch (e) {
    rs.initiate({ _id: 'rs0', members: [{ _id: 0, host: '${MEMBER_HOST}' }] });
    print('Initiated rs0.');
  }
"

echo "Waiting for PRIMARY election..."
until mongosh "${LOCAL_URI}" --quiet --eval "db.hello().isWritablePrimary" 2>/dev/null | grep -q "true"; do
  sleep 1
done

echo "Creating admin and mongotUser accounts..."
mongosh "${LOCAL_URI}" --quiet --eval "
  const adminDb = db.getSiblingDB('admin');
  try {
    adminDb.createUser({
      user: '${MONGO_ADMIN_USER:-veceval}',
      pwd: '${MONGO_ADMIN_PASSWORD:-veceval}',
      roles: [{ role: 'root', db: 'admin' }]
    });
    print('Created admin user.');
  } catch (e) {
    print('Admin user note: ' + e.message);
  }
  adminDb.auth('${MONGO_ADMIN_USER:-veceval}', '${MONGO_ADMIN_PASSWORD:-veceval}');
  try {
    adminDb.createUser({
      user: 'mongotUser',
      pwd: '${MONGOT_PASSWORD:-mongotpass}',
      roles: [
        { role: 'searchCoordinator', db: 'admin' },
        { role: 'readAnyDatabase', db: 'admin' }
      ]
    });
    print('Created mongotUser.');
  } catch (e) {
    print('mongotUser note: ' + e.message);
  }
"
echo "MongoDB Replica Set and users initialized."
